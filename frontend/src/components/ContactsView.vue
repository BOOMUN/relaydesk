<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { Check, Minus, Search, Tag, Trash2, UserRound, X } from '@lucide/vue'
import { api } from '../api'
import ContactAvatar from './ContactAvatar.vue'
import { useLocale } from '../i18n'
import type { Bootstrap, Contact } from '../types'

const props = defineProps<{ session: Bootstrap }>()
const contacts = ref<Contact[]>([])
const { locale } = useLocale()
const search = ref('')
const selected = ref<Contact | null>(null)
const tagInput = ref('')
const selectedContactIds = ref<Set<number>>(new Set())
const deletingContacts = ref(false)
const canDeleteContacts = computed(() => ['admin', 'manager'].includes(props.session.user.role))
const selectedContactCount = computed(() => selectedContactIds.value.size)
const allContactsSelected = computed(() => (
  contacts.value.length > 0
  && contacts.value.every((contact) => selectedContactIds.value.has(contact.id))
))
const someContactsSelected = computed(() => (
  contacts.value.some((contact) => selectedContactIds.value.has(contact.id))
))
let searchTimer: number | undefined

async function loadContacts() {
  const params = search.value.trim() ? `?search=${encodeURIComponent(search.value.trim())}` : ''
  const rows = await api.get<Contact[]>(`/api/contacts${params}`)
  contacts.value = rows
  const visibleIds = new Set(rows.map((contact) => contact.id))
  selectedContactIds.value = new Set(
    [...selectedContactIds.value].filter((contactId) => visibleIds.has(contactId)),
  )
}

async function saveContact() {
  if (!selected.value) return
  const tags = tagInput.value.split(',').map((item) => item.trim()).filter(Boolean)
  selected.value = await api.patch<Contact>(`/api/contacts/${selected.value.id}`, {
    display_name: selected.value.display_name,
    language: selected.value.language,
    tags,
  })
  tagInput.value = selected.value.tags.join(', ')
  await loadContacts()
}

function openContact(contact: Contact) {
  selected.value = { ...contact }
  tagInput.value = contact.tags.join(', ')
}

function toggleContactSelection(contactId: number) {
  const next = new Set(selectedContactIds.value)
  if (next.has(contactId)) next.delete(contactId)
  else next.add(contactId)
  selectedContactIds.value = next
}

function toggleSelectAllContacts() {
  if (allContactsSelected.value) {
    selectedContactIds.value = new Set()
    return
  }
  selectedContactIds.value = new Set(contacts.value.map((contact) => contact.id))
}

async function deleteSelectedContacts() {
  if (!canDeleteContacts.value || !selectedContactIds.value.size || deletingContacts.value) return
  const contactIds = [...selectedContactIds.value]
  const confirmed = window.confirm(
    locale.value === 'zh-TW'
      ? `確定永久刪除已勾選的 ${contactIds.length} 位客戶？其客戶資料、會話及訊息記錄都會一併刪除，且無法復原。`
      : `确定永久删除已勾选的 ${contactIds.length} 位客户？其客户资料、会话及消息记录都会一并删除，且无法恢复。`,
  )
  if (!confirmed) return

  deletingContacts.value = true
  try {
    const results = await Promise.allSettled(
      contactIds.map((contactId) => api.delete(`/api/contacts/${contactId}`)),
    )
    const failedIds = contactIds.filter((_, index) => results[index].status === 'rejected')
    if (selected.value && contactIds.includes(selected.value.id) && !failedIds.includes(selected.value.id)) {
      selected.value = null
    }
    selectedContactIds.value = new Set(failedIds)
    await loadContacts()
    if (failedIds.length) {
      const deletedCount = contactIds.length - failedIds.length
      window.alert(
        locale.value === 'zh-TW'
          ? `已刪除 ${deletedCount} 位客戶，另有 ${failedIds.length} 位刪除失敗，請重試。`
          : `已删除 ${deletedCount} 位客户，另有 ${failedIds.length} 位删除失败，请重试。`,
      )
    }
  } catch (error) {
    window.alert(error instanceof Error ? error.message : (locale.value === 'zh-TW' ? '批量刪除失敗，請重試' : '批量删除失败，请重试'))
  } finally {
    deletingContacts.value = false
  }
}

function formatDate(value: string) {
  return new Intl.DateTimeFormat(locale.value === 'zh-TW' ? 'zh-TW' : 'zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date(value))
}

watch(search, () => {
  window.clearTimeout(searchTimer)
  searchTimer = window.setTimeout(loadContacts, 250)
})
onMounted(loadContacts)
</script>

<template>
  <div class="page-view contacts-view">
    <section class="page-toolbar">
      <div>
        <p class="section-kicker">Customer directory</p>
        <h2>{{ locale === 'zh-TW' ? '客戶資料' : '客户资料' }}</h2>
      </div>
      <div class="contacts-toolbar-actions">
        <div class="search-box wide-search"><Search :size="16" /><input v-model="search" :placeholder="locale === 'zh-TW' ? '搜尋姓名或手機號碼' : '搜索姓名或手机号'" /></div>
        <button
          v-if="canDeleteContacts"
          class="danger-button contacts-bulk-delete"
          type="button"
          :disabled="deletingContacts || !selectedContactCount"
          @click="deleteSelectedContacts"
        >
          <Trash2 :size="15" />
          {{ deletingContacts
            ? (locale === 'zh-TW' ? '刪除中' : '删除中')
            : `${locale === 'zh-TW' ? '批量刪除' : '批量删除'}${selectedContactCount ? ` (${selectedContactCount})` : ''}` }}
        </button>
      </div>
    </section>

    <section class="panel table-panel">
      <table class="data-table">
        <thead>
          <tr>
            <th>{{ locale === 'zh-TW' ? '客戶' : '客户' }}</th>
            <th>WhatsApp</th>
            <th>{{ locale === 'zh-TW' ? '最近識別語言' : '最近识别语言' }}</th>
            <th>{{ locale === 'zh-TW' ? '標籤' : '标签' }}</th>
            <th>{{ locale === 'zh-TW' ? '首次進入' : '首次进入' }}</th>
            <th class="contact-actions-heading">
              <button
                v-if="canDeleteContacts"
                class="contact-select-all"
                type="button"
                role="checkbox"
                :aria-checked="someContactsSelected && !allContactsSelected ? 'mixed' : allContactsSelected"
                :disabled="deletingContacts || !contacts.length"
                @click="toggleSelectAllContacts"
              >
                <span :class="['contact-check-indicator', { selected: allContactsSelected, mixed: someContactsSelected && !allContactsSelected }]">
                  <Check v-if="allContactsSelected" :size="13" />
                  <Minus v-else-if="someContactsSelected" :size="13" />
                </span>
                {{ locale === 'zh-TW' ? '全部勾選' : '全部勾选' }}
              </button>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="contact in contacts" :key="contact.id">
            <td><div class="table-person"><ContactAvatar :contact="contact" class="contact-avatar" /><strong>{{ contact.display_name }}</strong></div></td>
            <td>{{ contact.phone }}</td>
            <td>{{ contact.language }}</td>
            <td><div class="profile-tags"><span v-for="tag in contact.tags" :key="tag">{{ tag }}</span><span v-if="!contact.tags.length" class="muted-tag">{{ locale === 'zh-TW' ? '無' : '无' }}</span></div></td>
            <td>{{ formatDate(contact.created_at) }}</td>
            <td>
              <div class="contact-row-actions">
                <button class="secondary-button compact-button" type="button" @click="openContact(contact)">{{ locale === 'zh-TW' ? '編輯' : '编辑' }}</button>
                <button
                  v-if="canDeleteContacts"
                  :class="['contact-row-selector', { selected: selectedContactIds.has(contact.id) }]"
                  type="button"
                  role="checkbox"
                  :aria-checked="selectedContactIds.has(contact.id)"
                  :aria-label="`${locale === 'zh-TW' ? '勾選' : '勾选'} ${contact.display_name}`"
                  :disabled="deletingContacts"
                  @click="toggleContactSelection(contact.id)"
                >
                  <Check v-if="selectedContactIds.has(contact.id)" :size="14" />
                </button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
      <div v-if="!contacts.length" class="empty-state"><UserRound :size="28" /><span>{{ locale === 'zh-TW' ? '暫無聯絡人' : '暂无联系人' }}</span></div>
    </section>

    <Transition name="modal">
    <div v-if="selected" class="modal-backdrop" @click.self="selected = null">
      <form class="modal-panel small-modal" @submit.prevent="saveContact">
        <div class="modal-heading">
          <div><p class="section-kicker">Contact</p><h2>{{ locale === 'zh-TW' ? '編輯客戶資料' : '编辑客户资料' }}</h2></div>
          <button type="button" class="icon-button" :title="locale === 'zh-TW' ? '關閉' : '关闭'" @click="selected = null"><X :size="19" /></button>
        </div>
        <label><span>{{ locale === 'zh-TW' ? '顯示名稱' : '显示名称' }}</span><input v-model="selected.display_name" required /></label>
        <p class="muted-copy">{{ locale === 'zh-TW' ? 'AI 會依每則客戶訊息自動識別語言；此資料僅供檢視。' : 'AI 会按每条客户消息自动识别语言；此资料仅供查看。' }}</p>
        <label><span><Tag :size="14" />{{ locale === 'zh-TW' ? '標籤' : '标签' }}</span><input v-model="tagInput" :placeholder="locale === 'zh-TW' ? '售後, 重點客戶' : '售后, 重点客户'" /></label>
        <div class="modal-actions"><button type="button" class="secondary-button" @click="selected = null">{{ locale === 'zh-TW' ? '取消' : '取消' }}</button><button class="primary-button" type="submit">{{ locale === 'zh-TW' ? '儲存' : '保存' }}</button></div>
      </form>
    </div>
    </Transition>
  </div>
</template>
