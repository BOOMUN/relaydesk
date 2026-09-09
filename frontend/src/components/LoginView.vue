<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ArrowRight, CheckCircle2, Clock3, LockKeyhole, MessageSquareText, Users } from '@lucide/vue'
import { ApiError, api } from '../api'
import { useLocale } from '../i18n'
import type { Bootstrap } from '../types'

const emit = defineEmits<{ authenticated: [session: Bootstrap] }>()
const { locale } = useLocale()
// Credentials must be entered by the operator; never ship account values in
// the client bundle or pre-fill them on the login screen.
const email = ref('')
const password = ref('')
const loading = ref(false)
const error = ref('')
const captchaRequired = ref(false)
const captchaChallengeUrl = ref('')
const captchaPayload = ref('')
const captchaWidget = ref<
  (HTMLElement & { verify: () => Promise<{ payload: string } | null> }) | null
>(null)
const lockRemainingSeconds = ref(0)
const lockStorageKey = 'relaydesk-login-lock-until'
let lockTimer: number | undefined

interface LoginErrorDetails {
  captcha_required?: boolean
  captcha_challenge_url?: string
  retry_after_seconds?: number
}

const lockCountdown = computed(() => {
  const minutes = Math.floor(lockRemainingSeconds.value / 60)
  const seconds = lockRemainingSeconds.value % 60
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
})

function stopLockCountdown() {
  if (lockTimer !== undefined) window.clearInterval(lockTimer)
  lockTimer = undefined
}

function updateLockCountdown(lockUntil: number) {
  lockRemainingSeconds.value = Math.max(0, Math.ceil((lockUntil - Date.now()) / 1000))
  if (lockRemainingSeconds.value === 0) {
    stopLockCountdown()
    sessionStorage.removeItem(lockStorageKey)
  }
}

function startLockCountdown(seconds: number) {
  const lockUntil = Date.now() + Math.max(1, Math.ceil(seconds)) * 1000
  sessionStorage.setItem(lockStorageKey, String(lockUntil))
  stopLockCountdown()
  updateLockCountdown(lockUntil)
  lockTimer = window.setInterval(() => updateLockCountdown(lockUntil), 250)
}

function clearCaptcha() {
  captchaRequired.value = false
  captchaChallengeUrl.value = ''
  captchaPayload.value = ''
}

function captchaVerified(event: Event) {
  const detail = (event as CustomEvent<{ payload?: string }>).detail
  captchaPayload.value = detail?.payload || ''
  if (captchaPayload.value) error.value = ''
}

function captchaExpired() {
  captchaPayload.value = ''
}

watch(email, () => {
  // A proof is bound to the normalized account and source IP. Discard it if
  // the operator edits the email address.
  if (captchaRequired.value) clearCaptcha()
})

onMounted(() => {
  const storedLockUntil = Number(sessionStorage.getItem(lockStorageKey) || 0)
  if (Number.isFinite(storedLockUntil) && storedLockUntil > Date.now()) {
    stopLockCountdown()
    updateLockCountdown(storedLockUntil)
    lockTimer = window.setInterval(() => updateLockCountdown(storedLockUntil), 250)
  } else {
    sessionStorage.removeItem(lockStorageKey)
  }
})

onBeforeUnmount(stopLockCountdown)

async function login() {
  if (lockRemainingSeconds.value > 0) return
  loading.value = true
  error.value = ''
  try {
    if (captchaRequired.value && !captchaPayload.value) {
      const result = await captchaWidget.value?.verify()
      captchaPayload.value = result?.payload || ''
      if (!captchaPayload.value) {
        error.value = locale.value === 'zh-TW' ? '請先完成安全驗證' : '请先完成安全验证'
        return
      }
    }
    const session = await api.post<Bootstrap>('/api/auth/login', {
      email: email.value,
      password: password.value,
      captcha_payload: captchaPayload.value || undefined,
    })
    clearCaptcha()
    emit('authenticated', session)
  } catch (reason) {
    error.value = reason instanceof Error ? reason.message : '登入失敗'
    captchaPayload.value = ''
    if (reason instanceof ApiError && reason.details && typeof reason.details === 'object') {
      const details = reason.details as LoginErrorDetails
      if (typeof details.retry_after_seconds === 'number' && details.retry_after_seconds > 0) {
        startLockCountdown(details.retry_after_seconds)
      }
      // Locked responses deliberately carry no challenge URL. The visible
      // error remains identical, so account existence is never disclosed.
      captchaRequired.value = Boolean(
        details.captcha_required && details.captcha_challenge_url,
      )
      captchaChallengeUrl.value = details.captcha_challenge_url || ''
    }
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <main class="login-page">
    <section class="login-brand">
      <div class="login-brand-name">
        <span class="brand-symbol brand-symbol-large">A</span>
        <span>RelayDesk</span>
      </div>
      <div class="login-copy">
        <p class="eyebrow">WhatsApp Customer Operations</p>
        <h1>{{ locale === 'zh-TW' ? '讓 AI 與人工客服在同一個工作台協作' : '让 AI 与人工客服在同一个工作台协作' }}</h1>
        <div class="login-capabilities">
          <span><MessageSquareText :size="18" />{{ locale === 'zh-TW' ? '共享會話收件匣' : '共享会话收件箱' }}</span>
          <span><CheckCircle2 :size="18" />{{ locale === 'zh-TW' ? '可追蹤的 Agent 決策' : '可追踪的 Agent 决策' }}</span>
          <span><Users :size="18" />{{ locale === 'zh-TW' ? '明確的人工接管邊界' : '明确的人工接管边界' }}</span>
        </div>
      </div>
      <p class="login-version">Local framework · v0.1</p>
    </section>

    <section class="login-form-section">
      <form class="login-form" @submit.prevent="login">
        <div class="login-form-heading">
          <LockKeyhole :size="22" />
          <div>
            <h2>{{ locale === 'zh-TW' ? '登入客服工作台' : '登录客服工作台' }}</h2>
            <p>{{ locale === 'zh-TW' ? '使用團隊帳號繼續' : '使用团队账号继续' }}</p>
          </div>
        </div>
        <label>
          <span>{{ locale === 'zh-TW' ? '電子郵件' : '邮箱' }}</span>
          <input v-model="email" type="email" autocomplete="username" required />
        </label>
        <label>
          <span>{{ locale === 'zh-TW' ? '密碼' : '密码' }}</span>
          <input v-model="password" type="password" autocomplete="current-password" required />
        </label>
        <section v-if="captchaRequired" class="login-captcha" aria-label="登入安全驗證">
          <p>{{ locale === 'zh-TW' ? '請完成安全驗證後繼續登入' : '请完成安全验证后继续登录' }}</p>
          <altcha-widget
            v-if="captchaChallengeUrl"
            :key="captchaChallengeUrl"
            ref="captchaWidget"
            :challenge="captchaChallengeUrl"
            :language="locale.toLowerCase()"
            type="checkbox"
            auto="off"
            @verified="captchaVerified"
            @expired="captchaExpired"
          />
        </section>
        <p v-if="lockRemainingSeconds > 0" class="login-lock-countdown" role="timer" aria-live="polite">
          <Clock3 :size="17" />
          <span>{{ locale === 'zh-TW' ? '登入已暫停，請稍候' : '登录已暂停，请稍候' }}</span>
          <strong>{{ lockCountdown }}</strong>
        </p>
        <p v-if="error" class="form-error">{{ error }}</p>
        <button class="primary-button login-button" type="submit" :disabled="loading || lockRemainingSeconds > 0">
          <span>{{ loading ? (locale === 'zh-TW' ? '正在登入' : '正在登录') : (locale === 'zh-TW' ? '進入工作台' : '进入工作台') }}</span>
          <ArrowRight :size="17" />
        </button>
      </form>
    </section>
  </main>
</template>
