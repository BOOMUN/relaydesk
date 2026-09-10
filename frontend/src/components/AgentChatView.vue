<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref } from 'vue'
import { Bot, ChevronDown, ListTree, RotateCcw, Send, Sparkles, User } from '@lucide/vue'
import { api, ApiError } from '../api'
import { useLocale } from '../i18n'
import MessageBody from './MessageBody.vue'

const { locale } = useLocale()
const traditional = computed(() => locale.value === 'zh-TW')

type Source = { title?: string; source?: string; item_urls?: string[] }
type ModelCall = {
  stage?: string
  status?: string
  model?: string
  error_code?: string
  latency_ms?: number
  skipped?: boolean
}
type Reply = {
  answer: string
  dialogue_state: Record<string, unknown>
  reply_mode: 'model' | 'fallback' | 'guided'
  sources: Source[]
  handoff: boolean
  route?: string
  reason?: string | null
  awaiting_input?: string | null
  trace?: {
    specialists?: string[]
    tool_calls?: { tool?: string; detail?: string }[]
    order_form?: Record<string, string>
  }
  model_diagnostics?: {
    calls?: ModelCall[]
    call_count?: number
    fallback_used?: boolean
    failure_stage?: string | null
    elapsed_ms?: number
  }
}
type Turn = { role: 'user' | 'assistant'; content: string; reply?: Reply }
type LogEntry = { label: string; detail?: string; tone: 'ok' | 'info' | 'warn' | 'fail' }

const SESSION_KEY = 'agentchat.preview.session'
const TURNS_KEY = 'agentchat.preview.turns'

function loadSavedTurns(): Turn[] {
  try {
    const raw = localStorage.getItem(TURNS_KEY)
    const parsed = raw ? JSON.parse(raw) : []
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

const sessionId = ref(localStorage.getItem(SESSION_KEY) || '')
if (!sessionId.value) {
  sessionId.value = crypto.randomUUID()
  localStorage.setItem(SESSION_KEY, sessionId.value)
}
const turns = ref<Turn[]>(loadSavedTurns())
const draft = ref('')
const pending = ref(false)
const error = ref('')
const needsPublish = ref(false)
const dialogueState = ref<Record<string, unknown> | null>(null)
const openLogs = ref<Set<number>>(new Set())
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

function toggleLog(index: number) {
  const next = new Set(openLogs.value)
  if (next.has(index)) next.delete(index)
  else next.add(index)
  openLogs.value = next
}

function decisionLog(reply: Reply): LogEntry[] {
  const zh = traditional.value
  const entries: LogEntry[] = []
  const routeLabels: Record<string, string> = zh
    ? { chat: '智能回覆', clarify: '主動追問客戶', handoff: '轉人工', fallback: '備用回覆' }
    : { chat: '智能回复', clarify: '主动追问客户', handoff: '转人工', fallback: '备用回复' }
  entries.push({
    label: zh ? '意圖路由' : '意图路由',
    detail: routeLabels[reply.route || ''] || reply.route || (zh ? '未知' : '未知'),
    tone: 'info',
  })
  if (reply.reason) {
    const reason = reply.reason.startsWith('model_')
      ? (zh ? '模型調用異常，轉人工兜底' : '模型调用异常，转人工兜底')
      : reply.reason
    entries.push({
      label: zh ? '觸發原因' : '触发原因',
      detail: reason,
      tone: 'info',
    })
  }
  const trace = reply.trace
  if (trace) {
    const specialistLabels: Record<string, string> = zh
      ? { 'general-purpose': '知識檢索專員', pricing_specialist: '報價檢索專員' }
      : { 'general-purpose': '知识检索专员', pricing_specialist: '报价检索专员' }
    for (const name of trace.specialists || []) {
      entries.push({
        label: zh ? '處理專員' : '处理专员',
        detail: specialistLabels[name] || name,
        tone: 'info',
      })
    }
    const toolLabels: Record<string, string> = zh
      ? {
          search_knowledge: '知識庫檢索',
          search_product_prices: '實時價格查詢',
          record_order_field: '記錄訂單信息',
          request_human_handoff: '轉人工請求',
        }
      : {
          search_knowledge: '知识库检索',
          search_product_prices: '实时价格查询',
          record_order_field: '记录订单信息',
          request_human_handoff: '转人工请求',
        }
    for (const call of trace.tool_calls || []) {
      const tool = toolLabels[call.tool || ''] || call.tool || ''
      if (!tool) continue
      entries.push({
        label: zh ? '選用工具' : '选用工具',
        detail: call.detail ? `${tool}：${call.detail}` : tool,
        tone: 'info',
      })
    }
    const fieldLabels: Record<string, string> = zh
      ? { destination: '目的地', days: '使用天數', departure_date: '出發日期', pickup_method: '取還方式' }
      : { destination: '目的地', days: '使用天数', departure_date: '出发日期', pickup_method: '取还方式' }
    const collected = Object.entries(trace.order_form || {})
      .filter(([, value]) => value)
      .map(([field, value]) => `${fieldLabels[field] || field}=${value}`)
    if (collected.length) {
      entries.push({
        label: zh ? '訂單進度' : '订单进度',
        detail: collected.join('，'),
        tone: 'ok',
      })
    }
  }
  const stageLabels: Record<string, string> = zh
    ? { deep_agent: '智能體執行（主客服＋專員）' }
    : { deep_agent: '智能体执行（主客服＋专员）' }
  for (const call of reply.model_diagnostics?.calls || []) {
    const stage = stageLabels[call.stage || ''] || call.stage || (zh ? '模型調用' : '模型调用')
    if (call.skipped) {
      entries.push({ label: stage, detail: zh ? '跳過（前序階段失敗）' : '跳过（前序阶段失败）', tone: 'warn' })
      continue
    }
    const latency = typeof call.latency_ms === 'number' ? `${(call.latency_ms / 1000).toFixed(1)}s` : ''
    if (call.status === 'success') {
      entries.push({ label: stage, detail: `${zh ? '成功' : '成功'} ${latency}`.trim(), tone: 'ok' })
    } else {
      entries.push({
        label: stage,
        detail: `${zh ? '失敗' : '失败'}${call.error_code ? `（${call.error_code}）` : ''} ${latency}`.trim(),
        tone: 'fail',
      })
    }
  }
  const modeLabels: Record<string, string> = zh
    ? { model: '模型生成回覆', guided: '規則引導回覆（未經模型）', fallback: '備用回覆（本輪模型未完成）' }
    : { model: '模型生成回复', guided: '规则引导回复（未经模型）', fallback: '备用回复（本轮模型未完成）' }
  entries.push({
    label: zh ? '回覆方式' : '回复方式',
    detail: modeLabels[reply.reply_mode] || reply.reply_mode,
    tone: reply.reply_mode === 'fallback' ? 'warn' : reply.reply_mode === 'guided' ? 'info' : 'ok',
  })
  const awaitingLabels: Record<string, string> = zh
    ? { customer_reply: '等待客戶回覆' }
    : { customer_reply: '等待客户回复' }
  if (reply.awaiting_input) {
    entries.push({
      label: zh ? '對話狀態' : '对话状态',
      detail: awaitingLabels[reply.awaiting_input] || reply.awaiting_input,
      tone: 'info',
    })
  }
  if (reply.handoff) {
    entries.push({
      label: zh ? '對話狀態' : '对话状态',
      detail: zh ? '建議轉人工（試聊模式，未真實轉接）' : '建议转人工（试聊模式，未真实转接）',
      tone: 'warn',
    })
  }
  const elapsed = reply.model_diagnostics?.elapsed_ms
  if (typeof elapsed === 'number') {
    entries.push({
      label: zh ? '本輪耗時' : '本轮耗时',
      detail: `${(elapsed / 1000).toFixed(1)}s`,
      tone: 'info',
    })
  }
  return entries
}

async function scrollToLatest() {
  await nextTick()
  if (transcript.value) transcript.value.scrollTop = transcript.value.scrollHeight
}

function reset() {
  generation++
  controller?.abort()
  controller = null
  sessionId.value = crypto.randomUUID()
  localStorage.setItem(SESSION_KEY, sessionId.value)
  localStorage.removeItem(TURNS_KEY)
  turns.value = []
  dialogueState.value = null
  draft.value = ''
  pending.value = false
  error.value = ''
  needsPublish.value = false
  void nextTick(() => input.value?.focus())
}

function persistTurns() {
  try {
    localStorage.setItem(TURNS_KEY, JSON.stringify(turns.value.slice(-48)))
  } catch { /* Storage full or unavailable: context still lives server-side. */ }
}

async function send() {
  const message = draft.value.trim()
  if (!message || pending.value) return
  const requestGeneration = ++generation
  const priorTurns = turns.value.map(({ role, content }) => ({ role, content })).slice(-24)
  const priorState = dialogueState.value
  controller = new AbortController()
  pending.value = true
  error.value = ''
  turns.value.push({ role: 'user', content: message })
  persistTurns()
  draft.value = ''
  void scrollToLatest()
  try {
    const reply = await api.post<Reply>('/api/agent-preview', {
      message,
      history: priorTurns,
      session_id: sessionId.value,
      dialogue_state: priorState,
    })
    if (requestGeneration !== generation) return
    needsPublish.value = false
    dialogueState.value = reply.dialogue_state
    turns.value.push({ role: 'assistant', content: reply.answer, reply })
    persistTurns()
    void scrollToLatest()
  } catch (reason) {
    if (requestGeneration !== generation) return
    // Only remove this uncompleted local turn; retry cannot send a real message.
    turns.value.pop()
    persistTurns()
    draft.value = message
    if (reason instanceof ApiError && reason.status === 409) {
      needsPublish.value = true
      error.value = ''
    } else {
      error.value = reason instanceof Error
        ? reason.message
        : (traditional.value ? '暫時無法回覆，請重試。' : '暂时无法回复，请重试。')
    }
  } finally {
    if (requestGeneration === generation) {
      pending.value = false
      controller = null
      await nextTick()
      input.value?.focus()
    }
  }
}

onBeforeUnmount(() => {
  controller?.abort()
})
</script>

<template>
  <div class="chat-view">
    <div class="chat-toolbar">
      <span class="chat-agent-badge"><Bot :size="16" :stroke-width="1.9" />AI</span>
      <button class="secondary-button" type="button" :title="traditional ? '重新開始' : '重新开始'" @click="reset">
        <RotateCcw :size="14" />{{ traditional ? '重新開始' : '重新开始' }}
      </button>
    </div>

    <div ref="transcript" class="chat-transcript" aria-live="polite" aria-relevant="additions text" :aria-busy="pending">
      <div v-if="needsPublish" class="chat-empty">
        <Bot :size="30" :stroke-width="1.6" />
        <p>{{ traditional ? '尚未發佈 AI 配置，請先完成發佈後再開始對話。' : '尚未发布 AI 配置，请先完成发布后再开始对话。' }}</p>
      </div>
      <div v-else-if="!turns.length" class="chat-empty">
        <Sparkles :size="30" :stroke-width="1.6" />
        <p>{{ traditional ? '直接向 AI 提問，測試它如何回答客戶。' : '直接向 AI 提问，测试它如何回答客户。' }}</p>
      </div>

      <article v-for="(turn, index) in turns" :key="index" :class="['chat-turn', turn.role]">
        <span class="chat-avatar" aria-hidden="true">
          <User v-if="turn.role === 'user'" :size="15" :stroke-width="1.9" />
          <Bot v-else :size="15" :stroke-width="1.9" />
        </span>
        <div class="chat-bubble">
          <MessageBody :body="turn.content" />
          <p v-if="turn.reply?.reply_mode === 'fallback'" class="chat-note">
            {{ traditional ? '本輪模型未能完成，已按現有資料繼續回覆。' : '本轮模型未能完成，已按现有资料继续回复。' }}
          </p>
          <div v-if="turn.reply && sourceLinks(turn.reply.sources).length" class="chat-sources">
            <a v-for="link in sourceLinks(turn.reply.sources)" :key="link.href" :href="link.href" target="_blank" rel="noopener noreferrer">{{ link.label }}</a>
          </div>
          <div v-if="turn.reply" class="chat-decision">
            <button
              type="button"
              class="chat-decision-toggle"
              :aria-expanded="openLogs.has(index)"
              @click="toggleLog(index)"
            >
              <ListTree :size="13" :stroke-width="1.9" />
              {{ traditional ? '決策路線' : '决策路线' }}
              <ChevronDown :size="13" :class="['chat-decision-chevron', { open: openLogs.has(index) }]" />
            </button>
            <ol v-if="openLogs.has(index)" class="chat-decision-log">
              <li v-for="(entry, entryIndex) in decisionLog(turn.reply)" :key="entryIndex" :class="entry.tone">
                <span class="chat-decision-label">{{ entry.label }}</span>
                <span v-if="entry.detail" class="chat-decision-detail">{{ entry.detail }}</span>
              </li>
            </ol>
          </div>
        </div>
      </article>

      <div v-if="pending" class="chat-turn assistant">
        <span class="chat-avatar" aria-hidden="true"><Bot :size="15" :stroke-width="1.9" /></span>
        <div class="chat-bubble chat-typing" role="status">
          <span class="typing-dot" /><span class="typing-dot" /><span class="typing-dot" />
        </div>
      </div>
    </div>

    <p v-if="error" class="form-error chat-error" role="alert">{{ error }}</p>

    <form class="chat-composer" @submit.prevent="send">
      <textarea
        ref="input"
        v-model="draft"
        rows="1"
        maxlength="2000"
        :disabled="pending || needsPublish"
        :placeholder="traditional ? '輸入訊息，Enter 送出，Shift+Enter 換行' : '输入消息，Enter 发送，Shift+Enter 换行'"
        @keydown.enter.exact.prevent="send"
      />
      <button class="primary-button chat-send" type="submit" :disabled="pending || needsPublish || !draft.trim()" :title="traditional ? '送出' : '发送'">
        <Send :size="16" />{{ traditional ? '送出' : '发送' }}
      </button>
    </form>
  </div>
</template>

<style scoped>
.chat-view {
  height: 100%;
  min-height: 0;
  display: flex;
  flex-direction: column;
  background: var(--surface);
}

.chat-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 20px;
  border-bottom: 1px solid var(--line);
}

.chat-agent-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-weight: 600;
  font-size: 13px;
  color: var(--text, #222a1f);
}

.chat-transcript {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 22px clamp(16px, 8vw, 120px);
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.chat-empty {
  margin: auto;
  display: grid;
  place-items: center;
  gap: 12px;
  text-align: center;
  color: var(--text-muted, #5d6753);
  font-size: 14px;
  padding: 30px 16px;
}

.chat-turn {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  max-width: 78%;
}

.chat-turn.user {
  align-self: flex-end;
  flex-direction: row-reverse;
}

.chat-avatar {
  flex: none;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  background: #f2faf7;
  color: #0c5644;
  border: 1px solid #cbecdd;
}

.chat-turn.user .chat-avatar {
  background: #f4f6f1;
  color: #454f3d;
  border-color: #e6eadf;
}

.chat-bubble {
  padding: 11px 14px;
  border-radius: 12px;
  border: 1px solid #e6eadf;
  background: #ffffffff;
  overflow-wrap: anywhere;
  font-size: 14px;
  animation: chat-bubble-in 180ms ease-out;
}

@keyframes chat-bubble-in {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

.chat-turn.user .chat-bubble {
  background: #f2faf7;
  border-color: #cbecdd;
}

.chat-note {
  font-size: 12px;
  color: #5a3d07;
  margin: 8px 0 0;
}

.chat-sources {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  margin-top: 8px;
  font-size: 12px;
}

.chat-sources a {
  color: #147e62;
}

.chat-decision {
  margin-top: 10px;
  border-top: 1px dashed #e6eadf;
  padding-top: 8px;
}

.chat-decision-toggle {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  border: none;
  background: none;
  padding: 2px 0;
  cursor: pointer;
  font-size: 12px;
  color: #5d6753;
}

.chat-decision-toggle:hover {
  color: #0c5644;
}

.chat-decision-chevron {
  transition: transform 0.15s ease;
}

.chat-decision-chevron.open {
  transform: rotate(180deg);
}

.chat-decision-log {
  list-style: none;
  margin: 8px 0 2px;
  padding: 0 0 0 10px;
  border-left: 2px solid #e6eadf;
  display: grid;
  gap: 6px;
  font-size: 12px;
}

.chat-decision-log li {
  display: flex;
  align-items: baseline;
  gap: 8px;
  position: relative;
}

.chat-decision-log li::before {
  content: '';
  position: absolute;
  left: -15px;
  top: 7px;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #96a087;
}

.chat-decision-log li.ok::before { background: #157f4b; }
.chat-decision-log li.info::before { background: #147e62; }
.chat-decision-log li.warn::before { background: #9b690d; }
.chat-decision-log li.fail::before { background: #d45b51; }

.chat-decision-label {
  flex: none;
  color: #454f3d;
  font-weight: 600;
}

.chat-decision-detail {
  color: #5d6753;
  overflow-wrap: anywhere;
}

.chat-typing {
  display: inline-flex;
  gap: 5px;
  align-items: center;
}

.typing-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #96a087;
  animation: chat-typing-bounce 1.1s infinite ease-in-out;
}

.typing-dot:nth-child(2) { animation-delay: 0.15s; }
.typing-dot:nth-child(3) { animation-delay: 0.3s; }

@keyframes chat-typing-bounce {
  0%, 60%, 100% { transform: translateY(0); opacity: 0.55; }
  30% { transform: translateY(-4px); opacity: 1; }
}

.chat-error {
  margin: 0;
  padding: 8px 20px 0;
}

.chat-composer {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  padding: 14px 20px;
  border-top: 1px solid var(--line);
}

.chat-composer textarea {
  flex: 1;
  min-width: 0;
  resize: none;
  min-height: 42px;
  max-height: 160px;
  padding: 10px 12px;
  border: 1px solid #ccd4c1;
  border-radius: 10px;
  font: inherit;
  font-size: 14px;
  color: #222a1f;
  background: #ffffffff;
  box-sizing: border-box;
}

.chat-send {
  flex: none;
}

@media (max-width: 680px) {
  .chat-transcript { padding: 16px 12px; }
  .chat-turn { max-width: 100%; }
  .chat-toolbar, .chat-composer { padding-left: 12px; padding-right: 12px; }
}
</style>
