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
    last_tool?: string | null
    requested_tool_query?: string | null
    retrieval_query?: string | null
    rewritten_query?: string | null
    query_rewrite_count?: number
    product_intent?: boolean
    knowledge_only?: boolean
    used_evidence_ids?: string[]
    evidence?: { evidence_id?: string; title?: string; source_type?: string }[]
    context_intent?: string | null
    context_query?: string | null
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
    ? { pricing: '報價查詢', knowledge: '知識檢索', order: '訂單查詢', greeting: '問候', handoff: '轉人工' }
    : { pricing: '报价查询', knowledge: '知识检索', order: '订单查询', greeting: '问候', handoff: '转人工' }
  entries.push({
    label: zh ? '意圖路由' : '意图路由',
    detail: routeLabels[reply.route || ''] || reply.route || (zh ? '未知' : '未知'),
    tone: 'info',
  })
  const reasonLabels: Record<string, string> = zh
    ? {
        missing_customer_input: '缺少關鍵資訊，主動追問客戶',
        missing_customer_input_no_progress: '客戶連續未提供關鍵資訊，停止追問',
        model_requested_handoff: '模型判斷需要人工處理',
        structured_product_match: '命中商品目錄結構化資料',
        missing_business_knowledge: '知識庫缺少相關資料，轉人工處理',
        selected_structured_product: '客戶已選定商品，直接回覆連結',
        system_failure: '查詢暫時不可用',
        agent_handoff: '工作流程判斷轉人工',
      }
    : {
        missing_customer_input: '缺少关键信息，主动追问客户',
        missing_customer_input_no_progress: '客户连续未提供关键信息，停止追问',
        model_requested_handoff: '模型判断需要人工处理',
        structured_product_match: '命中商品目录结构化数据',
        missing_business_knowledge: '知识库缺少相关资料，转人工处理',
        selected_structured_product: '客户已选定商品，直接回复链接',
        system_failure: '查询暂时不可用',
        agent_handoff: '工作流程判断转人工',
      }
  if (reply.reason) {
    entries.push({
      label: zh ? '觸發原因' : '触发原因',
      detail: reasonLabels[reply.reason] || reply.reason,
      tone: 'info',
    })
  }
  const trace = reply.trace
  if (trace) {
    const toolLabels: Record<string, string> = zh
      ? {
          search_support_knowledge: '知識檢索工具',
          query_product_prices: '價格查詢工具',
          lookup_customer_order: '訂單查詢工具（唯讀）',
          get_vip_plan: 'VIP 計劃查詢',
          transfer_to_human: '轉人工',
        }
      : {
          search_support_knowledge: '知识检索工具',
          query_product_prices: '价格查询工具',
          lookup_customer_order: '订单查询工具（只读）',
          get_vip_plan: 'VIP 计划查询',
          transfer_to_human: '转人工',
        }
    if (trace.last_tool) {
      const tool = toolLabels[trace.last_tool] || trace.last_tool
      entries.push({
        label: zh ? '選用工具' : '选用工具',
        detail: trace.requested_tool_query
          ? `${tool}：${trace.requested_tool_query}`
          : tool,
        tone: 'info',
      })
    }
    if (trace.retrieval_query && trace.retrieval_query !== trace.requested_tool_query) {
      entries.push({
        label: zh ? '檢索詞' : '检索词',
        detail: trace.retrieval_query,
        tone: 'info',
      })
    }
    if (trace.rewritten_query) {
      entries.push({
        label: zh ? '檢索改寫' : '检索改写',
        detail: trace.rewritten_query,
        tone: 'info',
      })
    }
    for (const item of trace.evidence || []) {
      if (!item.title) continue
      const kind = item.source_type === 'structured_product'
        ? (zh ? '結構化商品' : '结构化商品')
        : (zh ? '知識庫' : '知识库')
      entries.push({
        label: zh ? '命中資料' : '命中资料',
        detail: `${item.evidence_id ? `[${item.evidence_id}] ` : ''}${item.title}（${kind}）`,
        tone: 'ok',
      })
    }
    if (trace.knowledge_only) {
      entries.push({
        label: zh ? '作答限制' : '作答限制',
        detail: zh ? '僅使用知識庫資料' : '仅使用知识库资料',
        tone: 'info',
      })
    }
    if (trace.context_intent || trace.context_query) {
      const intent = trace.context_intent ? (routeLabels[trace.context_intent] || trace.context_intent) : ''
      entries.push({
        label: zh ? '對話上下文' : '对话上下文',
        detail: [intent, trace.context_query].filter(Boolean).join('：'),
        tone: 'info',
      })
    }
  }
  const stageLabels: Record<string, string> = zh
    ? { tool_routing: '工具路由（選擇能力）', retrieval_translation: '檢索翻譯', evidence_selection: '證據篩選', answer_generation: '回答生成' }
    : { tool_routing: '工具路由（选择能力）', retrieval_translation: '检索翻译', evidence_selection: '证据筛选', answer_generation: '回答生成' }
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
    ? { pricing_filter: '等待客戶補充目的地或篩選條件', product_selection: '等待客戶選擇商品編號' }
    : { pricing_filter: '等待客户补充目的地或筛选条件', product_selection: '等待客户选择商品编号' }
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
