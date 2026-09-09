<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { MessageCircle, RotateCcw, Send } from '@lucide/vue'
import { useLocale } from '../i18n'
import MessageBody from './MessageBody.vue'

const props = defineProps<{ versionId: number | null; versionNumber: number | null }>()
const { locale } = useLocale()
const traditional = computed(() => locale.value === 'zh-TW')
type Source = { title?: string; source?: string; item_urls?: string[] }
type Reply = {
  answer: string; dialogue_state: Record<string, unknown>; reply_mode: 'model' | 'fallback' | 'guided'
  sources: Source[]; handoff: boolean; model_diagnostics: { fallback_used?: boolean }
  profile_version_id: number | null
}
type Turn = { role: 'user' | 'assistant'; content: string; reply?: Reply }
const turns = ref<Turn[]>([])
const draft = ref('')
const pending = ref(false)
const error = ref('')
const dialogueState = ref<Record<string, unknown> | null>(null)
const transcript = ref<HTMLElement | null>(null)
const input = ref<HTMLTextAreaElement | null>(null)
let generation = 0
let controller: AbortController | null = null

function sourceLinks(sources: Source[]) {
  const links = new Map<string, string>()
  for (const source of sources || []) {
    for (const candidate of source.item_urls?.length ? source.item_urls : [source.source]) {
      if (!candidate) continue
      try {
        const url = new URL(candidate)
        if (['https:', 'http:'].includes(url.protocol)) links.set(url.href, source.title || url.hostname)
      } catch { /* Ignore invalid links. */ }
    }
  }
  return [...links].map(([href, label]) => ({ href, label }))
}

async function scrollToLatest() {
  await nextTick()
  if (transcript.value) transcript.value.scrollTop = transcript.value.scrollHeight
}

function reset() {
  generation++
  controller?.abort()
  controller = null
  turns.value = []
  dialogueState.value = null
  draft.value = ''
  pending.value = false
  error.value = ''
}

function useExample() {
  draft.value = traditional.value ? '我想去日本租哪個好' : '我想去日本租哪个好'
  input.value?.focus()
}

async function send() {
  const message = draft.value.trim()
  if (!message || pending.value || !props.versionId) return
  const requestGeneration = ++generation
  const priorTurns = turns.value.map(({ role, content }) => ({ role, content })).slice(-24)
  const priorState = dialogueState.value
  controller = new AbortController()
  pending.value = true
  error.value = ''
  turns.value.push({ role: 'user', content: message })
  draft.value = ''
  void scrollToLatest()
  try {
    const response = await fetch('/api/agent-preview', {
      method: 'POST', credentials: 'include', signal: controller.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, history: priorTurns, dialogue_state: priorState }),
    })
    const data = await response.json()
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '本次试聊未完成，请重试')
    if (requestGeneration !== generation) return
    const reply = data as Reply
    dialogueState.value = reply.dialogue_state
    turns.value.push({ role: 'assistant', content: reply.answer, reply })
    void scrollToLatest()
  } catch (reason) {
    if (requestGeneration !== generation) return
    // Only remove this uncompleted local turn; retry cannot send a real message.
    turns.value.pop()
    draft.value = message
    error.value = reason instanceof Error ? reason.message : '试聊暂时不可用，请重试'
  } finally {
    if (requestGeneration === generation) {
      pending.value = false
      controller = null
      await nextTick()
      input.value?.focus()
    }
  }
}

watch(() => props.versionId, reset)
onBeforeUnmount(reset)
</script>

<template>
  <section class="panel agent-preview-panel" aria-labelledby="agent-preview-heading">
    <div class="preview-heading">
      <div><h3 id="agent-preview-heading"><MessageCircle :size="20" />{{ traditional ? '和 AI 試聊' : '和 AI 试聊' }}</h3><p>{{ traditional ? '使用已發布配置，不會發送給客人或實際轉人工。' : '使用已发布配置，不会发送给客人或实际转人工。' }}</p></div>
      <div class="preview-actions"><span v-if="versionNumber" class="status-pill">v{{ versionNumber }} {{ traditional ? '已發布' : '已发布' }}</span><button class="secondary-button" type="button" @click="reset"><RotateCcw :size="14" />{{ traditional ? '重新開始' : '重新开始' }}</button></div>
    </div>
    <p v-if="!versionId" class="empty-state">{{ traditional ? '請先發布一個代理版本，再開始試聊。' : '请先发布一个代理版本，再开始试聊。' }}</p>
    <template v-else>
      <div ref="transcript" class="preview-transcript" aria-live="polite" aria-relevant="additions text" :aria-busy="pending">
        <div v-if="!turns.length" class="preview-empty"><p>{{ traditional ? '用客人的問法試試，看看 AI 如何推薦和追問。' : '用客人的问法试试，看看 AI 如何推荐和追问。' }}</p><button type="button" class="preview-example" @click="useExample">{{ traditional ? '我想去日本租哪個好' : '我想去日本租哪个好' }}</button></div>
        <article v-for="(turn, index) in turns" :key="index" :class="['preview-turn', turn.role]">
          <div class="preview-turn-label"><strong>{{ turn.role === 'user' ? (traditional ? '你（模擬客人）' : '你（模拟客人）') : 'AI' }}</strong><span v-if="turn.reply" :class="['preview-mode', turn.reply.reply_mode]">{{ turn.reply.reply_mode === 'fallback' ? (traditional ? '備用回答' : '备用回答') : turn.reply.reply_mode === 'guided' ? (traditional ? '諮詢引導' : '咨询引导') : 'AI 回答' }}</span></div>
          <MessageBody :body="turn.content" />
          <p v-if="turn.reply?.reply_mode === 'fallback'" class="preview-reply-note">{{ traditional ? '本輪模型未能完成，已按現有資料繼續回覆。' : '本轮模型未能完成，已按现有资料继续回复。' }}</p>
          <div v-if="turn.reply && sourceLinks(turn.reply.sources).length" class="preview-sources"><a v-for="link in sourceLinks(turn.reply.sources)" :key="link.href" :href="link.href" target="_blank" rel="noopener noreferrer">{{ link.label }}</a></div>
          <p v-if="turn.reply?.handoff" class="preview-reply-note">{{ traditional ? '此處僅展示轉人工回答，沒有執行實際轉接。' : '此处仅展示转人工回答，没有执行实际转接。' }}</p>
        </article>
        <div v-if="pending" class="preview-pending" role="status">{{ traditional ? '正在回覆…' : '正在回复…' }}</div>
      </div>
      <p v-if="error" class="form-error" role="alert">{{ error }}</p>
      <form class="preview-composer" @submit.prevent="send"><label class="preview-input"><span>{{ traditional ? '輸入試聊內容' : '输入试聊内容' }}</span><textarea ref="input" v-model="draft" rows="2" maxlength="2000" :disabled="pending" :placeholder="traditional ? '例如：一個人使用' : '例如：一个人使用'" @keydown.enter.exact.prevent="send" /></label><button class="primary-button" type="submit" :disabled="pending || !draft.trim()"><Send :size="16" />{{ pending ? (traditional ? '回覆中' : '回复中') : (traditional ? '發送試聊' : '发送试聊') }}</button></form>
    </template>
  </section>
</template>

<style scoped>
.agent-preview-panel { padding: 22px; margin-bottom: 20px; }
.preview-heading,.preview-actions,.preview-turn-label,.preview-composer { display: flex; align-items: center; gap: 12px; }
.preview-heading { justify-content: space-between; flex-wrap: wrap; }
.preview-heading h3 { display: flex; gap: 8px; align-items: center; margin: 0 0 6px; }
.preview-heading p,.preview-empty p { margin: 0; color: var(--text-muted, #667085); font-size: 13px; }
.preview-transcript { margin-top: 18px; padding: 16px; min-height: 160px; max-height: 520px; overflow-y: auto; background: #f7f9fc; border: 1px solid #e7ebf2; border-radius: 12px; }
.preview-empty { display: grid; place-items: center; gap: 14px; padding: 26px 12px; text-align: center; }
.preview-example { border: 1px solid #ced9ed; border-radius: 20px; color: #304f88; background: #fff; padding: 9px 16px; cursor: pointer; }
.preview-turn { margin: 0 36px 14px 0; padding: 14px 16px; border-radius: 12px; background: #fff; border: 1px solid #e6eaf1; overflow-wrap: anywhere; }
.preview-turn.user { margin: 0 0 14px 36px; background: #eef4ff; }
.preview-turn-label { justify-content: space-between; margin-bottom: 8px; font-size: 12px; color: #667085; }
.preview-mode { border-radius: 12px; padding: 3px 8px; color: #475467; background: #f2f4f7; }
.preview-mode.model { background: #ecfdf3; color: #027a48; }
.preview-mode.fallback { background: #fff4df; color: #925500; }
.preview-reply-note { font-size: 12px; color: #7a5b22; margin: 10px 0 0; }
.preview-sources { display: flex; flex-wrap: wrap; gap: 8px 16px; margin-top: 10px; font-size: 12px; }
.preview-sources a { color: #365ebd; }
.preview-pending { padding: 10px 4px; color: #667085; font-size: 13px; }
.preview-composer { margin-top: 16px; align-items: flex-end; }
.preview-input { flex: 1; min-width: 0; display: grid; gap: 6px; font-size: 12px; color: #667085; }
.preview-input textarea { width: 100%; resize: vertical; min-height: 72px; padding: 10px 12px; border: 1px solid #d0d5dd; border-radius: 10px; font: inherit; font-size: 14px; color: #24324a; background: #fff; box-sizing: border-box; }
@media (max-width: 680px) { .agent-preview-panel { padding: 16px; }.preview-heading { align-items: flex-start; }.preview-actions { width: 100%; justify-content: space-between; }.preview-composer { flex-wrap: wrap; }.preview-input { flex-basis: 100%; }.preview-turn,.preview-turn.user { margin-left: 0; margin-right: 0; } }
</style>
