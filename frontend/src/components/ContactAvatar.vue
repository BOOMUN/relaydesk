<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { Contact } from '../types'

const props = withDefaults(defineProps<{
  contact: Pick<Contact, 'id' | 'display_name'>
  eager?: boolean
}>(), {
  eager: false,
})

const imageFailed = ref(false)
const avatarSource = computed(() => `/api/contacts/${props.contact.id}/avatar`)
const initial = computed(() => props.contact.display_name.trim().slice(0, 1).toUpperCase() || '?')

watch(() => props.contact.id, () => {
  imageFailed.value = false
})
</script>

<template>
  <div class="whatsapp-contact-avatar">
    <span class="contact-avatar-fallback" aria-hidden="true">{{ initial }}</span>
    <img
      v-if="!imageFailed"
      class="contact-avatar-image"
      :src="avatarSource"
      alt=""
      :loading="eager ? 'eager' : 'lazy'"
      decoding="async"
      referrerpolicy="no-referrer"
      @error="imageFailed = true"
    />
    <slot />
  </div>
</template>
