<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  Activity,
  ArrowLeft,
  Bell,
  Bot,
  BookOpenText,
  Check,
  CheckCheck,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  CircleAlert,
  CircleUserRound,
  ClipboardList,
  Clock3,
  Copy,
  Filter,
  EyeOff,
  FileCheck2,
  Flag,
  History,
  Inbox,
  Languages,
  ListChecks,
  MessageCirclePlus,
  MessageSquareText,
  PanelRight,
  Plus,
  RefreshCw,
  RotateCcw,
  Rows3,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  StickyNote,
  Tag,
  Trash2,
  UserRoundCheck,
  Users,
  X,
  Zap,
} from '@lucide/vue'
import { api } from '../api'
import ContactAvatar from './ContactAvatar.vue'
import MessageBody from './MessageBody.vue'
import { playHandoffChime } from '../handoff-audio'
import { useLocale } from '../i18n'
import type {
  ActionExecution,
  Agent,
  AiHealth,
  AutomationFormSession,
  Bootstrap,
  Contact,
  Conversation,
  ConversationActivity,
  InboxStats,
  IdentityVerification,
  Message,
  MessageTranslation,
  QuickReply,
  Team,
  WhatsAppTemplate,
} from '../types'

const props = defineProps<{ session: Bootstrap }>()
const { locale, t } = useLocale()

const dismissedActionsStorageKey = [
  'relaydesk',
  'dismissed-action-errors',
  'v1',
  props.session.user.tenant_id,
  props.session.user.id,
].join(':')

function readDismissedActionIds() {
  if (typeof window === 'undefined') return new Set<string>()
  try {
    const stored = JSON.parse(window.localStorage.getItem(dismissedActionsStorageKey) || '[]')
    if (!Array.isArray(stored)) return new Set<string>()
    return new Set(stored.filter((value): value is string => typeof value === 'string'))
  } catch {
    return new Set<string>()
  }
}

function persistDismissedActionIds(ids: Set<string>) {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(
      dismissedActionsStorageKey,
      JSON.stringify([...ids].slice(-250)),
    )
  } catch {
    // Storage can be unavailable in private or restricted browser contexts.
  }
}

function readExistingProviderFailureCutoff() {
  const storageKey = `${dismissedActionsStorageKey}:provider-unavailable-before`
  if (typeof window === 'undefined') return Date.now()
  try {
    const stored = Number(window.localStorage.getItem(storageKey))
    if (Number.isFinite(stored) && stored > 0) return stored
    const cutoff = Date.now()
    window.localStorage.setItem(storageKey, String(cutoff))
    return cutoff
  } catch {
    return Date.now()
  }
}

const existingProviderFailureCutoff = readExistingProviderFailureCutoff()

const conversations = ref<Conversation[]>([])
const selected = ref<Conversation | null>(null)
const teams = ref<Team[]>([])
const agents = ref<Agent[]>([])
const quickReplies = ref<QuickReply[]>([])
const activity = ref<ConversationActivity[]>([])
const conversationActions = ref<ActionExecution[]>([])
const automationSessions = ref<AutomationFormSession[]>([])
const identityVerifications = ref<IdentityVerification[]>([])
const whatsappTemplates = ref<WhatsAppTemplate[]>([])
const stats = ref<InboxStats>({ all: 0, open: 0, pending: 0, solved: 0, unread: 0, unassigned: 0, mine: 0 })
const total = ref(0)
const page = ref(1)
const pageSize = 30

const queueView = ref('all')
const statusFilter = ref('all')
const priorityFilter = ref('')
const teamFilter = ref('')
const agentFilter = ref('')
const sort = ref('newest')
const search = ref('')
const showFilters = ref(false)
const showDetails = ref(false)
const showActivityDrawer = ref(false)

const loading = ref(true)
const refreshing = ref(false)
const activityLoading = ref(false)
const activityError = ref('')
const deliveryActionId = ref<number | null>(null)
const showQuickReplies = ref(false)
const quickReplySearch = ref('')
const errorMessage = ref('')
type ComposerMode = 'reply' | 'note'
type ComposerDraft = { body: string; mode: ComposerMode; revision: number }
type ConversationNotice = { tone: 'success' | 'warning' | 'error'; text: string }
const conversationDrafts = ref<Record<number, ComposerDraft>>({})
const sendingConversationIds = ref<Set<number>>(new Set())
const selectingConversationId = ref<number | null>(null)
const conversationNotices = ref<Record<number, ConversationNotice>>({})
const realtimeStatus = ref<'connecting' | 'connected' | 'reconnecting'>('connecting')
const syncError = ref('')
const unseenMessageCount = ref(0)
const expandedReplyGroups = ref<Set<string>>(new Set())
const locallyFlaggedReplyGroups = ref<Set<string>>(new Set())
const aiHealth = ref<AiHealth>({
  configured: props.session.integration.openai,
  status: props.session.integration.openai ? 'unknown' : 'unconfigured',
  last_success_at: null,
  last_error_code: null,
  model: null,
  in_flight: 0,
})
const aiHealthEndpointAvailable = ref(true)
const actionProcessingId = ref<string | null>(null)
const dismissedActionIds = ref<Set<string>>(readDismissedActionIds())
const showIdentityVerification = ref(false)
const verifyingIdentity = ref(false)
const identityForm = ref({
  method: 'order_details' as 'order_details' | 'registered_phone' | 'email_otp' | 'sms_otp' | 'staff_review',
  evidence_reference: '',
  evidence_hint: '',
  expires_minutes: 30,
})
const translations = ref<Record<number, string>>({})
const translationErrors = ref<Record<number, string>>({})
const translatingMessageId = ref<number | null>(null)
const translationMenu = ref<{ message: Message; x: number; y: number } | null>(null)
const conversationMenu = ref<{ conversation: Conversation; x: number; y: number } | null>(null)
const channelComposer = ref<'template' | 'buttons' | 'list' | null>(null)
const channelSending = ref(false)
const selectedTemplateId = ref<number | null>(null)
const templateParameters = ref<string[]>([])
const interactiveForm = ref({
  body: '',
  header: '',
  footer: '',
  buttonText: '查看選項',
  sectionTitle: '選項',
  buttons: [
    { id: 'option_1', title: '選項 1' },
    { id: 'option_2', title: '選項 2' },
  ],
  rows: [
    { id: 'row_1', title: '選項 1', description: '' },
    { id: 'row_2', title: '選項 2', description: '' },
  ],
})

const tagInput = ref('')
const customFields = ref<Array<{ key: string; value: string }>>([])
const savingContact = ref(false)
const profileDirty = ref(false)

const showSimulator = ref(false)
const simulating = ref(false)
const simulator = ref({ phone: '+8613900001000', display_name: '新客戶', body: '請問你們的退貨期限是多久？' })
const conversationList = ref<HTMLElement | null>(null)
const thread = ref<HTMLElement | null>(null)

let pollTimer: number | undefined
let aiHealthTimer: number | undefined
let searchTimer: number | undefined
let eventSource: EventSource | undefined
let syncPromise: Promise<void> | undefined
let syncQueued = false
let translationRequestSequence = 0
let selectionRequestSequence = 0
let selectedRefreshSequence = 0
let activityRequestSequence = 0
let actionRequestSequence = 0
let automationRequestSequence = 0
const mutationSequenceByConversation = new Map<number, number>()
let handoffEventsInitialized = false
let activeHandoffIds = new Set<number>()
let revealListOnNextRefresh = false

function conversationDraft(conversationId: number) {
  return conversationDrafts.value[conversationId] || { body: '', mode: 'reply' as ComposerMode, revision: 0 }
}

function updateConversationDraft(conversationId: number, patch: Partial<Pick<ComposerDraft, 'body' | 'mode'>>) {
  const current = conversationDraft(conversationId)
  const next = { ...current, ...patch }
  if (next.body === current.body && next.mode === current.mode) return
  conversationDrafts.value = {
    ...conversationDrafts.value,
    [conversationId]: { ...next, revision: current.revision + 1 },
  }
}

function clearConversationDraftIfUnchanged(conversationId: number, revision: number) {
  const current = conversationDraft(conversationId)
  if (current.revision !== revision) return
  conversationDrafts.value = {
    ...conversationDrafts.value,
    [conversationId]: { ...current, body: '', revision: current.revision + 1 },
  }
}

function setConversationSending(conversationId: number, value: boolean) {
  const next = new Set(sendingConversationIds.value)
  if (value) next.add(conversationId)
  else next.delete(conversationId)
  sendingConversationIds.value = next
}

function setConversationNotice(conversationId: number, notice?: ConversationNotice) {
  const next = { ...conversationNotices.value }
  if (notice) next[conversationId] = notice
  else delete next[conversationId]
  conversationNotices.value = next
}

const messageBody = computed<string>({
  get: () => selected.value ? conversationDraft(selected.value.id).body : '',
  set: (body) => {
    if (selected.value) updateConversationDraft(selected.value.id, { body })
  },
})

const composerMode = computed<ComposerMode>({
  get: () => selected.value ? conversationDraft(selected.value.id).mode : 'reply',
  set: (mode) => {
    if (selected.value) updateConversationDraft(selected.value.id, { mode })
  },
})

const sending = computed(() => (
  selected.value ? sendingConversationIds.value.has(selected.value.id) : false
))

const activeConversationNotice = computed(() => (
  selected.value ? conversationNotices.value[selected.value.id] : undefined
))

const queueTabs = computed(() => [
  { id: 'all', label: t('all'), icon: Inbox, count: stats.value.all },
  { id: 'mine', label: t('mine'), icon: CircleUserRound, count: stats.value.mine },
  { id: 'unassigned', label: t('unassigned'), icon: Users, count: stats.value.unassigned },
  { id: 'unread', label: t('unread'), icon: Bell, count: stats.value.unread },
])

const statusTabs = computed(() => [
  { id: 'all', label: t('all'), count: stats.value.all },
  { id: 'open', label: t('open'), count: stats.value.open },
  { id: 'pending', label: t('pending'), count: stats.value.pending },
  { id: 'solved', label: t('solved'), count: stats.value.solved },
])

const statusLabel = computed<Record<string, string>>(() => ({
  open: t('open'),
  pending: t('pending'),
  expired: locale.value === 'zh-TW' ? '視窗過期' : '窗口过期',
  solved: t('solved'),
  blocked: locale.value === 'zh-TW' ? '已封鎖' : '已阻止',
}))

const manualConversationStatuses = ['open', 'pending', 'solved', 'blocked'] as const
type ManualConversationStatus = typeof manualConversationStatuses[number]

const conversationStatusOptions = computed(() => manualConversationStatuses.map((value) => ({
  value,
  label: statusLabel.value[value],
})))

const priorityLabel = computed<Record<string, string>>(() => ({
  low: locale.value === 'zh-TW' ? '普通用戶' : '普通用户',
  normal: locale.value === 'zh-TW' ? '普通用戶' : '普通用户',
  high: locale.value === 'zh-TW' ? 'VIP 用戶' : 'VIP 用户',
  urgent: locale.value === 'zh-TW' ? 'VIP 用戶' : 'VIP 用户',
}))

const customerTierOptions = computed(() => [
  { value: 'normal', label: locale.value === 'zh-TW' ? '普通用戶' : '普通用户' },
  { value: 'high', label: locale.value === 'zh-TW' ? 'VIP 用戶' : 'VIP 用户' },
])

function customerTierPriority(priority: Conversation['priority']) {
  return priority === 'high' || priority === 'urgent' ? 'high' : 'normal'
}

const routeLabel = computed<Record<string, string>>(() => ({
  greeting: locale.value === 'zh-TW' ? '問候' : '问候',
  knowledge: locale.value === 'zh-TW' ? '知識庫' : '知识库',
  order: locale.value === 'zh-TW' ? '訂單工具' : '订单工具',
  handoff: locale.value === 'zh-TW' ? '人工接管' : '人工接管',
}))

const deliveryLabel = computed<Record<string, string>>(() => ({
  pending: locale.value === 'zh-TW' ? '傳送中' : '发送中',
  sent: locale.value === 'zh-TW' ? '已傳送' : '已发送',
  delivered: locale.value === 'zh-TW' ? '已送達' : '已送达',
  read: locale.value === 'zh-TW' ? '已讀' : '已读',
  played: locale.value === 'zh-TW' ? '已播放' : '已播放',
  failed: locale.value === 'zh-TW' ? '傳送失敗' : '发送失败',
  deleted: locale.value === 'zh-TW' ? '已刪除' : '已删除',
  unconfirmed: locale.value === 'zh-TW' ? '結果待確認' : '结果待确认',
}))

type MessageSource = NonNullable<Message['metadata_json']['sources']>[number]
type ReplyGroup = {
  key: string
  primary: Message
  parts: Message[]
  sources: MessageSource[]
  sessionStarted: boolean
}
type TimelineDay = { key: string; label: string; groups: ReplyGroup[] }

const selectedMessages = computed(() => selected.value?.messages || [])
const timelineDays = computed<TimelineDay[]>(() => {
  const ordered = [...selectedMessages.value].sort((left, right) => {
    const difference = new Date(left.created_at).getTime() - new Date(right.created_at).getTime()
    return difference || left.id - right.id
  })
  const groups: ReplyGroup[] = []
  let lastSessionId = ''
  for (let index = 0; index < ordered.length; index += 1) {
    const primary = ordered[index]
    const parts = [primary]
    const partCount = Number(primary.metadata_json.part_count || 1)
    const partIndex = Number(primary.metadata_json.part_index || 1)
    const explicitGroup = String(
      primary.metadata_json.reply_group_id
      || primary.metadata_json.source_message_id
      || '',
    )
    if (primary.sender_type === 'ai' && partCount > 1 && partIndex === 1) {
      for (let expected = 2; expected <= partCount; expected += 1) {
        const candidate = ordered[index + 1]
        if (!candidate || candidate.sender_type !== 'ai') break
        const candidateGroup = String(
          candidate.metadata_json.reply_group_id
          || candidate.metadata_json.source_message_id
          || '',
        )
        const sameExplicitGroup = explicitGroup ? candidateGroup === explicitGroup : true
        const sameSession = !primary.metadata_json.ai_context_session_id
          || !candidate.metadata_json.ai_context_session_id
          || primary.metadata_json.ai_context_session_id === candidate.metadata_json.ai_context_session_id
        if (
          !sameExplicitGroup
          || !sameSession
          || Number(candidate.metadata_json.part_count || 1) !== partCount
          || Number(candidate.metadata_json.part_index || 1) !== expected
        ) break
        parts.push(candidate)
        index += 1
      }
    }
    const sessionId = String(primary.metadata_json.ai_context_session_id || '')
    const isAiReply = primary.sender_type === 'ai'
    const sessionStarted = Boolean(isAiReply && lastSessionId && sessionId && sessionId !== lastSessionId)
    if (isAiReply && sessionId) lastSessionId = sessionId
    groups.push({
      key: explicitGroup ? `reply-${explicitGroup}` : `message-${primary.id}`,
      primary,
      parts,
      sources: uniqueSources(parts),
      sessionStarted,
    })
  }

  const days: TimelineDay[] = []
  for (const group of groups) {
    const key = messageDayKey(group.primary.created_at)
    const previous = days[days.length - 1]
    if (!previous || previous.key !== key) {
      days.push({ key, label: formatMessageDay(group.primary.created_at), groups: [group] })
    } else {
      previous.groups.push(group)
    }
  }
  return days
})
const totalPages = computed(() => Math.max(1, Math.ceil(total.value / pageSize)))
const pageDescription = computed(() => {
  if (!total.value) return '0'
  const start = (page.value - 1) * pageSize + 1
  const end = Math.min(page.value * pageSize, total.value)
  return `${start}-${end} / ${total.value}`
})
const filteredQuickReplies = computed(() => {
  const term = quickReplySearch.value.trim().toLowerCase()
  return quickReplies.value.filter((item) => {
    if (!term) return true
    return `${item.shortcut} ${item.title} ${item.body}`.toLowerCase().includes(term)
  })
})
const selectedTemplate = computed(() => (
  whatsappTemplates.value.find((item) => item.id === selectedTemplateId.value) || null
))
const visibleActions = computed(() => conversationActions.value
  .filter((item) => ['pending_confirmation', 'failed'].includes(item.status))
  .filter((item) => !(
    item.status === 'failed'
    && item.error_code === 'provider_unavailable'
    && new Date(item.created_at).getTime() <= existingProviderFailureCutoff
  ))
  .filter((item) => !dismissedActionIds.value.has(item.id))
  .slice(0, 4))

function dismissConversationAction(actionId: string) {
  const nextIds = new Set([...dismissedActionIds.value, actionId])
  dismissedActionIds.value = nextIds
  persistDismissedActionIds(nextIds)
}

const activeIdentityVerification = computed(() => identityVerifications.value.find((item) => (
  item.status === 'verified' && new Date(item.expires_at).getTime() > Date.now()
)) || null)
const latestAutomationSession = computed(() => (
  automationSessions.value.find((item) => ['active', 'paused'].includes(item.status))
  || automationSessions.value[0]
  || null
))
const automationFields = computed(() => latestAutomationSession.value?.definition_json.fields || [])
const automationProgress = computed(() => {
  const session = latestAutomationSession.value
  const total = automationFields.value.length
  if (!session || !total) return 0
  const answered = automationFields.value.filter((field) => (
    Boolean(field.key) && Object.hasOwn(session.answers_json, String(field.key))
  )).length
  return Math.round((answered / total) * 100)
})
const identitySectionVisible = computed(() => (
  identityVerifications.value.length > 0
  || conversationActions.value.some((item) => (
    item.status === 'pending_confirmation' && item.requires_identity_verification
  ))
))
const serviceWindowOpen = computed(() => Boolean(
  selected.value?.service_window_expires_at
  && new Date(selected.value.service_window_expires_at).getTime() > Date.now(),
))

const latestAiMessage = computed(() => (
  [...selectedMessages.value].reverse().find((message) => message.sender_type === 'ai') || null
))

const pendingFollowUp = computed(() => {
  const message = latestAiMessage.value
  if (!message?.metadata_json.awaiting_input) return null
  return {
    awaiting: message.metadata_json.awaiting_input,
    context: message.metadata_json.context_query || '',
  }
})

const handoffReason = computed(() => {
  if (!selected.value || selected.value.ai_enabled) return ''
  const message = [...selectedMessages.value].reverse().find((item) => (
    item.sender_type === 'ai' && item.metadata_json.route === 'handoff'
  ))
  return String(
    message?.metadata_json.safety_handoff_reason
    || message?.metadata_json.reason
    || selected.value.ai_route
    || '',
  )
})

const aiHealthLabel = computed(() => {
  if (!aiHealth.value.configured || aiHealth.value.status === 'unconfigured') {
    return locale.value === 'zh-TW' ? 'GPT 未設定' : 'GPT 未配置'
  }
  const labels: Record<AiHealth['status'], string> = locale.value === 'zh-TW'
    ? {
        unconfigured: 'GPT 未設定',
        unknown: 'GPT 已設定',
        healthy: 'GPT 正常',
        busy: 'GPT 忙碌',
        auth_error: 'GPT 驗證失效',
        unavailable: 'GPT 無法使用',
      }
    : {
        unconfigured: 'GPT 未配置',
        unknown: 'GPT 已配置',
        healthy: 'GPT 正常',
        busy: 'GPT 繁忙',
        auth_error: 'GPT 鉴权失效',
        unavailable: 'GPT 不可用',
      }
  const inFlight = aiHealth.value.in_flight > 0 ? ` · ${aiHealth.value.in_flight}` : ''
  return `${labels[aiHealth.value.status]}${inFlight}`
})

const aiHealthTone = computed(() => {
  if (aiHealth.value.status === 'healthy') return 'healthy'
  if (aiHealth.value.status === 'busy' || aiHealth.value.status === 'unknown') return 'unknown'
  if (aiHealth.value.status === 'auth_error' || aiHealth.value.status === 'unavailable') return 'error'
  return 'unconfigured'
})

const aiHealthTitle = computed(() => {
  const details = [aiHealthLabel.value]
  if (aiHealth.value.model) details.push(`模型：${aiHealth.value.model}`)
  if (aiHealth.value.last_success_at) {
    details.push(`最近成功：${formatFullMessageTime(aiHealth.value.last_success_at)}`)
  }
  if (aiHealth.value.last_error_code) details.push(`错误：${aiHealth.value.last_error_code}`)
  if (!aiHealthEndpointAvailable.value) {
    details.push(locale.value === 'zh-TW' ? '健康狀態暫時無法取得' : '健康状态暂时无法获取')
  }
  return details.join(' · ')
})

const realtimeLabel = computed(() => {
  if (realtimeStatus.value === 'connected') return locale.value === 'zh-TW' ? '即時更新' : '实时更新'
  if (realtimeStatus.value === 'reconnecting') return locale.value === 'zh-TW' ? '正在重連' : '正在重连'
  return locale.value === 'zh-TW' ? '正在連線' : '正在连接'
})

const serviceWindow = computed(() => {
  if (!selected.value?.service_window_expires_at) return locale.value === 'zh-TW' ? '未知' : '未知'
  const remaining = new Date(selected.value.service_window_expires_at).getTime() - Date.now()
  if (remaining <= 0) return locale.value === 'zh-TW' ? '已過期' : '已过期'
  const hours = Math.floor(remaining / 3_600_000)
  const minutes = Math.floor((remaining % 3_600_000) / 60_000)
  return locale.value === 'zh-TW' ? `${hours} 小時 ${minutes} 分鐘` : `${hours} 小时 ${minutes} 分钟`
})

function dateLocale() {
  return locale.value === 'zh-TW' ? 'zh-TW' : 'zh-CN'
}

function messageDayKey(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return 'unknown'
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()].join('-')
}

function formatMessageDay(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return locale.value === 'zh-TW' ? '未知日期' : '未知日期'
  const today = new Date()
  const yesterday = new Date(today)
  yesterday.setDate(today.getDate() - 1)
  if (date.toDateString() === today.toDateString()) return locale.value === 'zh-TW' ? '今天' : '今天'
  if (date.toDateString() === yesterday.toDateString()) return locale.value === 'zh-TW' ? '昨天' : '昨天'
  return new Intl.DateTimeFormat(dateLocale(), { year: 'numeric', month: 'long', day: 'numeric' }).format(date)
}

function formatListTime(value: string) {
  const date = new Date(value)
  const today = new Date()
  if (date.toDateString() === today.toDateString()) {
    return new Intl.DateTimeFormat(dateLocale(), { hour: '2-digit', minute: '2-digit' }).format(date)
  }
  return new Intl.DateTimeFormat(dateLocale(), { month: 'numeric', day: 'numeric' }).format(date)
}

function formatMessageTime(value: string) {
  return new Intl.DateTimeFormat(dateLocale(), { hour: '2-digit', minute: '2-digit' }).format(new Date(value))
}

function formatFullMessageTime(value: string) {
  return new Intl.DateTimeFormat(dateLocale(), {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }).format(new Date(value))
}

function formatActivityTime(value: string) {
  return new Intl.DateTimeFormat(dateLocale(), { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' }).format(new Date(value))
}

function formatRelativeActivityTime(value: string) {
  const elapsed = Math.max(0, Date.now() - new Date(value).getTime())
  const minutes = Math.floor(elapsed / 60_000)
  if (minutes < 1) return locale.value === 'zh-TW' ? '剛剛' : '刚刚'
  if (minutes < 60) return locale.value === 'zh-TW' ? `${minutes} 分鐘前` : `${minutes} 分钟前`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return locale.value === 'zh-TW' ? `${hours} 小時前` : `${hours} 小时前`
  const days = Math.floor(hours / 24)
  if (days < 7) return locale.value === 'zh-TW' ? `${days} 天前` : `${days} 天前`
  return formatActivityTime(value)
}

function formatDateTime(value: string) {
  return new Intl.DateTimeFormat(dateLocale(), {
    month: 'numeric',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(new Date(value))
}

function automationStatusLabel(status: AutomationFormSession['status']) {
  const labels: Record<AutomationFormSession['status'], string> = locale.value === 'zh-TW'
    ? { active: '收集中', paused: '已暫停', completed: '已完成', timed_out: '已超時', handed_off: '已轉人工' }
    : { active: '收集中', paused: '已暂停', completed: '已完成', timed_out: '已超时', handed_off: '已转人工' }
  return labels[status]
}

function automationWorkflowLabel(session: AutomationFormSession) {
  if (session.workflow_key === 'lead_qualification') {
    return locale.value === 'zh-TW' ? '線索資格' : '线索资格'
  }
  return locale.value === 'zh-TW' ? '訂單資料' : '订单资料'
}

function automationFieldPrompt(field: { key?: string; prompt?: string; prompt_en?: string | null }) {
  const fallback = String(field.key || (locale.value === 'zh-TW' ? '未命名欄位' : '未命名字段'))
  return String(field.prompt || field.prompt_en || fallback)
}

function automationFieldAnswered(field: { key?: string }) {
  return Boolean(
    latestAutomationSession.value
    && field.key
    && Object.hasOwn(latestAutomationSession.value.answers_json, field.key),
  )
}

function automationAnswer(field: { key?: string }) {
  if (!latestAutomationSession.value || !field.key) return ''
  const value = latestAutomationSession.value.answers_json[field.key]
  return typeof value === 'string' || typeof value === 'number'
    ? String(value)
    : JSON.stringify(value)
}

function messageNeedsTranslation(message: Message) {
  return message.content_type === 'text' && message.metadata_json.language === 'en'
}

const legacyCustomerSourceSection = /\r?\n\r?\n(?:Sources|参考来源|參考來源)[ \t]*\r?\n[\s\S]*?(?=\r?\n————————————(?:\r?\n|$)|$)/iu

function displayedMessageBody(message: Message) {
  if (message.sender_type !== 'ai' || !message.metadata_json.sources?.length) return message.body
  return message.body.replace(legacyCustomerSourceSection, '').replace(/\n{3,}/g, '\n\n')
}

function sourceHref(source: MessageSource) {
  const candidate = String(source.source_url || source.source || '').trim()
  return /^https?:\/\/[^\s]+$/i.test(candidate) ? candidate : null
}

function uniqueSources(messages: Message[]) {
  const seen = new Set<string>()
  const result: MessageSource[] = []
  for (const message of messages) {
    for (const source of message.metadata_json.sources || []) {
      const key = [source.document_id, source.product_id, sourceHref(source), source.title].join('|')
      if (seen.has(key)) continue
      seen.add(key)
      result.push(source)
    }
  }
  return result
}

function replyGroupText(group: ReplyGroup) {
  return group.parts.map((part) => displayedMessageBody(part)).join('\n\n')
}

function shouldCollapseReplyGroup(group: ReplyGroup) {
  const value = replyGroupText(group)
  return group.primary.sender_type === 'ai' && (value.length > 900 || value.split('\n').length > 18)
}

function isReplyGroupExpanded(group: ReplyGroup) {
  return expandedReplyGroups.value.has(group.key)
}

function toggleReplyGroup(group: ReplyGroup) {
  const next = new Set(expandedReplyGroups.value)
  if (next.has(group.key)) next.delete(group.key)
  else next.add(group.key)
  expandedReplyGroups.value = next
}

async function copyReplyGroup(group: ReplyGroup) {
  try {
    await navigator.clipboard.writeText(replyGroupText(group))
    if (selected.value) {
      setConversationNotice(selected.value.id, {
        tone: 'success',
        text: locale.value === 'zh-TW' ? '已複製 AI 回答' : '已复制 AI 回答',
      })
    }
  } catch {
    if (selected.value) {
      setConversationNotice(selected.value.id, {
        tone: 'error',
        text: locale.value === 'zh-TW' ? '無法複製，請手動選取內容' : '无法复制，请手动选择内容',
      })
    }
  }
}

function toggleLocalReplyFlag(group: ReplyGroup) {
  const next = new Set(locallyFlaggedReplyGroups.value)
  const removing = next.has(group.key)
  if (removing) next.delete(group.key)
  else next.add(group.key)
  locallyFlaggedReplyGroups.value = next
  if (selected.value) {
    setConversationNotice(selected.value.id, {
      tone: 'warning',
      text: removing
        ? (locale.value === 'zh-TW' ? '已移除目前頁面的待覆核標記' : '已移除当前页面的待复核标记')
        : (locale.value === 'zh-TW' ? '已在目前頁面標記待覆核，尚未提交伺服器' : '已在当前页面标记待复核，尚未提交服务器'),
    })
  }
}

function awaitingInputDescription(value: string | boolean | null | undefined = pendingFollowUp.value?.awaiting) {
  const labels: Record<string, string> = locale.value === 'zh-TW'
    ? {
        destination_or_product: '目的地或商品',
        destination: '目的地',
        product: '商品',
        rental_period: '租用日期或天數',
      }
    : {
        destination_or_product: '目的地或商品',
        destination: '目的地',
        product: '商品',
        rental_period: '租用日期或天数',
      }
  if (typeof value === 'string') return labels[value] || value
  return locale.value === 'zh-TW' ? '更多資料' : '更多信息'
}

function handoffReasonLabel(value: string) {
  const labels: Record<string, string> = locale.value === 'zh-TW'
    ? {
        handoff: '客戶需要人工協助',
        handoff_text: '回答已要求人工接管',
        language_mismatch: '回答語言不符合要求',
        insufficient_knowledge: '知識資料不足',
        low_confidence: '回答可信度不足',
        user_requested: '客戶要求人工客服',
      }
    : {
        handoff: '客户需要人工协助',
        handoff_text: '回答已要求人工接管',
        language_mismatch: '回答语言不符合要求',
        insufficient_knowledge: '知识资料不足',
        low_confidence: '回答可信度不足',
        user_requested: '客户要求人工客服',
      }
  return labels[value] || value.replaceAll('_', ' ')
}

function closeTranslationMenu() {
  translationMenu.value = null
}

function closeConversationMenu() {
  conversationMenu.value = null
}

function openConversationMenu(event: MouseEvent, conversation: Conversation) {
  closeTranslationMenu()
  const menuWidth = 208
  const menuHeight = 266
  conversationMenu.value = {
    conversation,
    x: Math.max(8, Math.min(event.clientX, window.innerWidth - menuWidth - 8)),
    y: Math.max(8, Math.min(event.clientY, window.innerHeight - menuHeight - 8)),
  }
}

async function updateConversationStatusFromMenu(status: ManualConversationStatus) {
  const target = conversationMenu.value?.conversation
  closeConversationMenu()
  if (!target || target.status === status) return

  if (selected.value?.id === target.id) {
    await updateConversation({ status })
    return
  }

  errorMessage.value = ''
  try {
    await api.patch<Conversation>(`/api/conversations/${target.id}`, { status })
    await Promise.all([refreshList(), refreshStats()])
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : (
      locale.value === 'zh-TW' ? '無法更新會話狀態' : '无法更新会话状态'
    )
  }
}

async function archiveConversationFromMenu() {
  const target = conversationMenu.value?.conversation
  closeConversationMenu()
  if (!target) return
  const prompt = locale.value === 'zh-TW'
    ? `確定從收件匣刪除「${target.contact.display_name}」的對話？\n\n對話內容與審計記錄會保留；客戶再次傳訊時會自動恢復。`
    : `确定从收件匣删除“${target.contact.display_name}”的对话？\n\n对话内容与审计记录会保留；客户再次发消息时会自动恢复。`
  if (!window.confirm(prompt)) return
  errorMessage.value = ''
  try {
    await api.delete(`/api/conversations/${target.id}`)
    if (selected.value?.id === target.id) {
      selected.value = null
      showDetails.value = false
      showActivityDrawer.value = false
      profileDirty.value = false
      messageBody.value = ''
      activity.value = []
      conversationActions.value = []
      automationSessions.value = []
      identityVerifications.value = []
      clearTemporaryTranslations()
    }
    await Promise.all([refreshList(), refreshStats()])
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : (
      locale.value === 'zh-TW' ? '無法刪除對話' : '无法删除对话'
    )
  }
}

function openTranslationMenu(event: MouseEvent, message: Message) {
  const menuWidth = 220
  const menuHeight = translations.value[message.id] || translationErrors.value[message.id] ? 116 : 64
  translationMenu.value = {
    message,
    x: Math.max(8, Math.min(event.clientX, window.innerWidth - menuWidth - 8)),
    y: Math.max(8, Math.min(event.clientY, window.innerHeight - menuHeight - 8)),
  }
}

function clearTemporaryTranslations() {
  translationRequestSequence += 1
  translations.value = {}
  translationErrors.value = {}
  translatingMessageId.value = null
  closeTranslationMenu()
}

async function translateContextMessage() {
  const target = translationMenu.value?.message
  if (!selected.value || !target || !messageNeedsTranslation(target) || translatingMessageId.value !== null) return
  const conversationId = selected.value.id
  const requestSequence = ++translationRequestSequence
  closeTranslationMenu()
  translatingMessageId.value = target.id
  const nextErrors = { ...translationErrors.value }
  delete nextErrors[target.id]
  translationErrors.value = nextErrors
  try {
    const result = await api.post<MessageTranslation>(
      `/api/conversations/${conversationId}/messages/${target.id}/translate`,
    )
    if (translationRequestSequence === requestSequence && selected.value?.id === conversationId) {
      translations.value = { ...translations.value, [target.id]: result.translated_text }
    }
  } catch (error) {
    if (translationRequestSequence === requestSequence && selected.value?.id === conversationId) {
      translationErrors.value = {
        ...translationErrors.value,
        [target.id]: error instanceof Error ? error.message : '翻譯失敗，請稍後再試',
      }
    }
  } finally {
    if (translationRequestSequence === requestSequence) translatingMessageId.value = null
  }
}

function hideContextTranslation() {
  const messageId = translationMenu.value?.message.id
  if (messageId === undefined) return
  const nextTranslations = { ...translations.value }
  const nextErrors = { ...translationErrors.value }
  delete nextTranslations[messageId]
  delete nextErrors[messageId]
  translations.value = nextTranslations
  translationErrors.value = nextErrors
  closeTranslationMenu()
}

function handleTranslationMenuKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') closeTranslationMenu()
}

function handleConversationMenuKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') closeConversationMenu()
}

function activityText(item: ConversationActivity) {
  if (item.action === 'conversation.note_added') return t('activityNote')
  if (item.action === 'conversation.message_sent') return t('activitySent')
  return t('activityUpdated')
}

function activityTone(item: ConversationActivity) {
  const action = item.action.toLowerCase()
  if (action.includes('failed') || action.includes('error')) return 'error'
  if (action.includes('handoff') || action.includes('blocked')) return 'warning'
  if (action.includes('ai') || action.includes('resume')) return 'ai'
  if (action.includes('whatsapp') || action.includes('message')) return 'whatsapp'
  return 'staff'
}

function prepareContactDraft(contact: Contact) {
  tagInput.value = ''
  customFields.value = Object.entries(contact.custom_attributes || {}).map(([key, value]) => ({
    key,
    value: typeof value === 'string' ? value : JSON.stringify(value),
  }))
  profileDirty.value = false
}

async function refreshStats() {
  stats.value = await api.get<InboxStats>('/api/inbox/stats')
}

async function refreshQuickReplies() {
  quickReplies.value = await api.get<QuickReply[]>('/api/quick-replies')
}

async function refreshList(selectFirst = false) {
  const params = new URLSearchParams({
    view: queueView.value,
    sort: sort.value,
    page: String(page.value),
    page_size: String(pageSize),
  })
  if (statusFilter.value !== 'all') params.set('status', statusFilter.value)
  if (priorityFilter.value) params.set('priority', priorityFilter.value)
  if (teamFilter.value) params.set('team_id', teamFilter.value)
  if (agentFilter.value) params.set('assigned_user_id', agentFilter.value)
  if (search.value.trim()) params.set('search', search.value.trim())
  const result = await api.getPage<Conversation[]>(`/api/conversations?${params}`)
  conversations.value = result.data
  total.value = result.total
  if (selectFirst && !selected.value && result.data.length) await selectConversation(result.data[0].id)
}

async function loadActivity(id: number) {
  const requestSequence = ++activityRequestSequence
  activityLoading.value = true
  activityError.value = ''
  try {
    const rows = await api.get<ConversationActivity[]>(`/api/conversations/${id}/activity`)
    if (requestSequence === activityRequestSequence && selected.value?.id === id) activity.value = rows
  } catch (error) {
    if (requestSequence === activityRequestSequence && selected.value?.id === id) {
      activityError.value = error instanceof Error ? error.message : (
        locale.value === 'zh-TW' ? '活動記錄載入失敗' : '活动记录加载失败'
      )
    }
    throw error
  } finally {
    if (requestSequence === activityRequestSequence) activityLoading.value = false
  }
}

async function reloadActivity() {
  if (!selected.value) return
  try {
    await loadActivity(selected.value.id)
  } catch {
    // The drawer renders the preserved API error and exposes an explicit retry action.
  }
}

function openActivityDrawer() {
  showActivityDrawer.value = true
  void reloadActivity()
}

function closeActivityDrawer() {
  showActivityDrawer.value = false
}

function handleActivityDrawerKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && showActivityDrawer.value) closeActivityDrawer()
}

async function loadConversationActions(id: number) {
  const requestSequence = ++actionRequestSequence
  const rows = await api.get<ActionExecution[]>(
    `/api/actions?conversation_id=${id}&limit=50`,
  )
  if (requestSequence === actionRequestSequence && selected.value?.id === id) conversationActions.value = rows
}

async function loadAutomationContext(id: number) {
  const requestSequence = ++automationRequestSequence
  const [sessions, verifications] = await Promise.all([
    api.get<AutomationFormSession[]>(`/api/automation/sessions?conversation_id=${id}&limit=20`),
    api.get<IdentityVerification[]>(
      `/api/automation/conversations/${id}/identity-verifications`,
    ),
  ])
  if (requestSequence === automationRequestSequence && selected.value?.id === id) {
    automationSessions.value = sessions
    identityVerifications.value = verifications
  }
}

async function loadWhatsAppTemplates() {
  whatsappTemplates.value = await api.get<WhatsAppTemplate[]>(
    '/api/whatsapp/templates?status=APPROVED',
  )
}

async function selectConversation(id: number) {
  if (profileDirty.value && selected.value && selected.value.id !== id) {
    const prompt = locale.value === 'zh-TW' ? '客戶資料尚未儲存，仍要切換會話嗎？' : '客户资料尚未保存，仍要切换会话吗？'
    if (!window.confirm(prompt)) return
  }
  if (selected.value?.id !== id) {
    clearTemporaryTranslations()
    automationSessions.value = []
    identityVerifications.value = []
  }
  const requestSequence = ++selectionRequestSequence
  selectingConversationId.value = id
  errorMessage.value = ''
  try {
    const detail = await api.patch<Conversation>(`/api/conversations/${id}`, { mark_read: true })
    if (requestSequence !== selectionRequestSequence) return
    selected.value = detail
    unseenMessageCount.value = 0
    prepareContactDraft(detail.contact)
    const index = conversations.value.findIndex((item) => item.id === id)
    if (index >= 0) conversations.value[index] = { ...conversations.value[index], unread_count: 0 }
    await Promise.allSettled([
      loadActivity(id),
      loadConversationActions(id),
      loadAutomationContext(id),
      refreshStats(),
    ])
    if (requestSequence === selectionRequestSequence && selected.value?.id === id) await scrollToBottom()
  } catch (error) {
    if (requestSequence === selectionRequestSequence) {
      errorMessage.value = error instanceof Error ? error.message : (
        locale.value === 'zh-TW' ? '無法載入會話' : '无法加载会话'
      )
    }
  } finally {
    if (requestSequence === selectionRequestSequence) selectingConversationId.value = null
  }
}

async function refreshSelected() {
  if (!selected.value) return
  const id = selected.value.id
  const requestSequence = ++selectedRefreshSequence
  const localContact = selected.value.contact
  const detail = await api.get<Conversation>(`/api/conversations/${id}`)
  if (requestSequence !== selectedRefreshSequence || selected.value?.id !== id) return
  if (profileDirty.value) detail.contact = localContact
  selected.value = detail
  if (!profileDirty.value) prepareContactDraft(detail.contact)
  await Promise.allSettled([loadActivity(id), loadConversationActions(id), loadAutomationContext(id)])
}

function syncFromServer() {
  syncQueued = true
  if (syncPromise) return syncPromise
  syncPromise = (async () => {
    refreshing.value = true
    try {
      while (syncQueued) {
        syncQueued = false
        await Promise.all([refreshList(), refreshStats(), refreshSelected(), refreshQuickReplies()])
      }
      syncError.value = ''
    } catch (error) {
      syncError.value = error instanceof Error ? error.message : (
        locale.value === 'zh-TW' ? '即時資料同步失敗' : '实时数据同步失败'
      )
      throw error
    } finally {
      refreshing.value = false
      syncPromise = undefined
    }
  })()
  return syncPromise
}

async function scrollToBottom() {
  await nextTick()
  if (thread.value) thread.value.scrollTop = thread.value.scrollHeight
}

function isThreadNearBottom() {
  if (!thread.value) return true
  return thread.value.scrollHeight - thread.value.scrollTop - thread.value.clientHeight < 96
}

function handleThreadScroll() {
  closeTranslationMenu()
  if (isThreadNearBottom()) unseenMessageCount.value = 0
}

async function scrollToLatest() {
  unseenMessageCount.value = 0
  await scrollToBottom()
}

function isPinnedHandoff(conversation: Conversation) {
  return conversation.status === 'pending'
    && conversation.ai_route === 'handoff'
    && !conversation.ai_enabled
}

async function applyLocalMessageActivity(
  conversationId: number,
  message: Pick<Message, 'body' | 'sender_type' | 'created_at'>,
) {
  const index = conversations.value.findIndex((item) => item.id === conversationId)
  if (index < 0) return
  const updated = {
    ...conversations.value[index],
    last_message: message.body,
    last_message_sender: message.sender_type,
    last_message_at: message.created_at,
    assigned_user_id: props.session.user.id,
    assigned_user: props.session.user.name,
    unread_count: 0,
  }
  if (sort.value !== 'newest' || page.value !== 1) {
    conversations.value[index] = updated
    return
  }
  const remaining = conversations.value.filter((item) => item.id !== updated.id)
  const insertAt = isPinnedHandoff(updated)
    ? 0
    : remaining.findIndex((item) => !isPinnedHandoff(item))
  remaining.splice(insertAt < 0 ? remaining.length : insertAt, 0, updated)
  conversations.value = remaining
  await nextTick()
  if (conversationList.value) conversationList.value.scrollTop = 0
}

async function updateConversation(patch: Record<string, unknown>) {
  if (!selected.value) return
  const conversationId = selected.value.id
  const requestSequence = (mutationSequenceByConversation.get(conversationId) || 0) + 1
  mutationSequenceByConversation.set(conversationId, requestSequence)
  const localContact = selected.value.contact
  const preserveLocalContact = profileDirty.value
  errorMessage.value = ''
  try {
    const updated = await api.patch<Conversation>(`/api/conversations/${conversationId}`, patch)
    const isCurrentMutation = mutationSequenceByConversation.get(conversationId) === requestSequence
    if (preserveLocalContact) updated.contact = localContact
    if (isCurrentMutation && selected.value?.id === conversationId) selected.value = updated
    await Promise.allSettled([
      refreshList(),
      refreshStats(),
      selected.value?.id === conversationId ? loadActivity(conversationId) : Promise.resolve(),
    ])
  } catch (error) {
    if (
      selected.value?.id === conversationId
      && mutationSequenceByConversation.get(conversationId) === requestSequence
    ) errorMessage.value = error instanceof Error ? error.message : '更新失敗'
  }
}

async function sendMessage() {
  if (!selected.value || !messageBody.value.trim() || sending.value) return
  const conversationId = selected.value.id
  const draft = conversationDraft(conversationId)
  const outboundBody = draft.body.trim()
  const isInternal = draft.mode === 'note'
  setConversationSending(conversationId, true)
  setConversationNotice(conversationId)
  errorMessage.value = ''
  let message: Message | null = null
  try {
    message = await api.post<Message>(`/api/conversations/${conversationId}/messages`, {
      body: outboundBody,
      internal: isInternal,
    })
  } catch (error) {
    const text = error instanceof Error ? error.message : '傳送失敗'
    setConversationNotice(conversationId, { tone: 'error', text })
    if (selected.value?.id === conversationId) errorMessage.value = text
    return
  } finally {
    setConversationSending(conversationId, false)
  }

  if (!message) return

  upsertSelectedMessage(conversationId, message)
  if (!isInternal) {
    if (selected.value?.id === conversationId) {
      selected.value.last_message = message.body
      selected.value.last_message_at = message.created_at
      selected.value.last_message_sender = message.sender_type
    }
    await applyLocalMessageActivity(conversationId, message)
  }
  if (selected.value?.id === conversationId) {
    selected.value.assigned_user_id = props.session.user.id
    selected.value.assigned_user = props.session.user.name
    showQuickReplies.value = false
  }
  clearConversationDraftIfUnchanged(conversationId, draft.revision)
  if (selected.value?.id === conversationId) await scrollToBottom()

  try {
    await Promise.all([
      refreshList(),
      refreshStats(),
      selected.value?.id === conversationId ? loadActivity(conversationId) : Promise.resolve(),
    ])
  } catch {
    setConversationNotice(conversationId, {
      tone: 'warning',
      text: locale.value === 'zh-TW'
        ? '訊息已傳送，列表同步稍有延遲'
        : '消息已发送，列表同步稍有延迟',
    })
  }
}

function upsertSelectedMessage(conversationId: number, message: Message) {
  if (selected.value?.id !== conversationId) return
  const messages = selected.value.messages || []
  const index = messages.findIndex((item) => item.id === message.id)
  selected.value.messages = index < 0
    ? [...messages, message]
    : messages.map((item) => item.id === message.id ? message : item)
}

function replaceSelectedMessage(updated: Message) {
  if (!selected.value?.messages) return
  selected.value.messages = selected.value.messages.map((item) => (
    item.id === updated.id ? updated : item
  ))
}

async function reconcileDelivery(message: Message) {
  if (!selected.value || deliveryActionId.value !== null) return
  const conversationId = selected.value.id
  deliveryActionId.value = message.id
  errorMessage.value = ''
  try {
    const updated = await api.post<Message>(
      `/api/conversations/${conversationId}/messages/${message.id}/delivery/reconcile`,
    )
    if (selected.value?.id === conversationId) replaceSelectedMessage(updated)
  } catch (error) {
    if (selected.value?.id !== conversationId) return
    errorMessage.value = error instanceof Error ? error.message : (
      locale.value === 'zh-TW' ? '無法更新傳送狀態' : '无法更新发送状态'
    )
  } finally {
    deliveryActionId.value = null
  }
}

async function retryDelivery(message: Message) {
  if (!selected.value || deliveryActionId.value !== null) return
  const conversationId = selected.value.id
  const prompt = locale.value === 'zh-TW'
    ? '確定重新傳送這則失敗訊息嗎？系統只允許重試明確失敗的訊息。'
    : '确定重新发送这条失败消息吗？系统只允许重试明确失败的消息。'
  if (!window.confirm(prompt)) return
  deliveryActionId.value = message.id
  errorMessage.value = ''
  try {
    const updated = await api.post<Message>(
      `/api/conversations/${conversationId}/messages/${message.id}/retry`,
    )
    if (selected.value?.id === conversationId) {
      replaceSelectedMessage(updated)
      await loadActivity(conversationId)
    }
  } catch (error) {
    if (selected.value?.id !== conversationId) return
    errorMessage.value = error instanceof Error ? error.message : (
      locale.value === 'zh-TW' ? '重試失敗' : '重试失败'
    )
  } finally {
    deliveryActionId.value = null
  }
}

function actionTitle(item: ActionExecution) {
  const labels: Record<string, string> = {
    'conversation.handoff': locale.value === 'zh-TW' ? '轉交人工客服' : '转交人工客服',
    'conversation.resume_ai': locale.value === 'zh-TW' ? '恢復 AI' : '恢复 AI',
    'contact.update_profile': locale.value === 'zh-TW' ? '更新聯絡人' : '更新联系人',
    'whatsapp.template.send': locale.value === 'zh-TW' ? '傳送 WhatsApp 範本' : '发送 WhatsApp 模板',
    'whatsapp.interactive.send': locale.value === 'zh-TW' ? '傳送互動訊息' : '发送互动消息',
    'order.sensitive.request': locale.value === 'zh-TW' ? '敏感訂單操作' : '敏感订单操作',
    'rest.api.call': 'REST API Action',
  }
  return labels[item.action_name] || item.action_name
}

function actionDescription(item: ActionExecution) {
  const description = item.failure_reason || item.confirmation_reason || item.purpose
  if (description === 'This model-proposed action changes customer or outbound channel state.') {
    return locale.value === 'zh-TW'
      ? '此操作由模型提出，將變更客戶或對外通訊管道的狀態。'
      : '此操作由模型提出，将变更客户或对外通信渠道的状态。'
  }
  return description
}

function actionMetadata(item: ActionExecution) {
  if (item.error_code) return item.error_code
  const requesterLabels: Record<ActionExecution['requested_by_type'], string> = {
    user: locale.value === 'zh-TW' ? '客服' : '客服',
    system: locale.value === 'zh-TW' ? '系統' : '系统',
    model: 'AI 模型',
  }
  const riskLabels: Record<ActionExecution['risk_level'], string> = {
    low: locale.value === 'zh-TW' ? '低風險' : '低风险',
    medium: locale.value === 'zh-TW' ? '中風險' : '中风险',
    high: locale.value === 'zh-TW' ? '高風險' : '高风险',
  }
  return `${requesterLabels[item.requested_by_type]} · ${riskLabels[item.risk_level]}`
}

function canConfirmAction(item: ActionExecution) {
  return !item.requires_identity_verification
    || item.identity_verified
    || activeIdentityVerification.value !== null
}

function openIdentityVerificationModal() {
  identityForm.value = {
    method: 'order_details',
    evidence_reference: '',
    evidence_hint: '',
    expires_minutes: 30,
  }
  errorMessage.value = ''
  showIdentityVerification.value = true
}

function closeIdentityVerificationModal() {
  identityForm.value.evidence_reference = ''
  showIdentityVerification.value = false
}

async function verifyIdentity() {
  if (!selected.value || verifyingIdentity.value || !identityForm.value.evidence_reference.trim()) return
  const conversationId = selected.value.id
  verifyingIdentity.value = true
  errorMessage.value = ''
  try {
    await api.post<IdentityVerification>(
      `/api/automation/conversations/${conversationId}/identity-verifications`,
      {
        ...identityForm.value,
        evidence_reference: identityForm.value.evidence_reference.trim(),
        evidence_hint: identityForm.value.evidence_hint.trim(),
      },
    )
    if (selected.value?.id === conversationId) {
      await Promise.all([loadAutomationContext(conversationId), loadConversationActions(conversationId)])
    }
    closeIdentityVerificationModal()
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : (
      locale.value === 'zh-TW' ? '身份核驗失敗' : '身份核验失败'
    )
  } finally {
    identityForm.value.evidence_reference = ''
    verifyingIdentity.value = false
  }
}

async function confirmConversationAction(item: ActionExecution) {
  if (!selected.value || actionProcessingId.value !== null) return
  const conversationId = selected.value.id
  if (!canConfirmAction(item)) {
    openIdentityVerificationModal()
    return
  }
  const prompt = item.requires_identity_verification
    ? (locale.value === 'zh-TW'
      ? '身份已核驗。確定批准此敏感操作交由人工執行嗎？系統不會自動修改訂單。'
      : '身份已核验。确定批准此敏感操作交由人工执行吗？系统不会自动修改订单。')
    : (locale.value === 'zh-TW' ? '確定批准執行此 Action 嗎？' : '确定批准执行此 Action 吗？')
  if (!window.confirm(prompt)) return
  actionProcessingId.value = item.id
  errorMessage.value = ''
  try {
    await api.post<ActionExecution>(`/api/actions/${item.id}/confirm`)
    await Promise.all([
      refreshList(),
      refreshStats(),
      selected.value?.id === conversationId ? refreshSelected() : Promise.resolve(),
    ])
  } catch (error) {
    if (selected.value?.id !== conversationId) return
    errorMessage.value = error instanceof Error ? error.message : 'Action 執行失敗'
  } finally {
    actionProcessingId.value = null
  }
}

async function rejectConversationAction(item: ActionExecution) {
  if (!selected.value) return
  const conversationId = selected.value.id
  const reason = window.prompt(locale.value === 'zh-TW' ? '請輸入拒絕原因' : '请输入拒绝原因')
  if (!reason?.trim()) return
  try {
    await api.post<ActionExecution>(`/api/actions/${item.id}/reject`, { reason: reason.trim() })
    if (selected.value?.id === conversationId) await loadConversationActions(conversationId)
  } catch (error) {
    if (selected.value?.id !== conversationId) return
    errorMessage.value = error instanceof Error ? error.message : 'Action 拒絕失敗'
  }
}

function openChannelComposer(mode: 'template' | 'buttons' | 'list') {
  channelComposer.value = mode
  errorMessage.value = ''
  if (mode === 'template') {
    selectedTemplateId.value ||= whatsappTemplates.value[0]?.id || null
  }
}

function addInteractiveItem() {
  if (channelComposer.value === 'buttons' && interactiveForm.value.buttons.length < 3) {
    const index = interactiveForm.value.buttons.length + 1
    interactiveForm.value.buttons.push({ id: `option_${index}`, title: `選項 ${index}` })
  }
  if (channelComposer.value === 'list' && interactiveForm.value.rows.length < 10) {
    const index = interactiveForm.value.rows.length + 1
    interactiveForm.value.rows.push({ id: `row_${index}`, title: `選項 ${index}`, description: '' })
  }
}

async function sendChannelMessage() {
  if (!selected.value || !channelComposer.value || channelSending.value) return
  const conversationId = selected.value.id
  const outboundMode = channelComposer.value
  channelSending.value = true
  setConversationNotice(conversationId)
  errorMessage.value = ''
  let message: Message | null = null
  try {
    if (outboundMode === 'template') {
      if (!selectedTemplateId.value) throw new Error('請選擇已批准的 WhatsApp 範本')
      const components = templateParameters.value.length
        ? [{ type: 'body', parameters: templateParameters.value.map((text) => ({ type: 'text', text })) }]
        : []
      message = await api.post<Message>(
        `/api/conversations/${conversationId}/whatsapp/template`,
        { template_id: selectedTemplateId.value, components },
      )
    } else {
      if (!interactiveForm.value.body.trim()) throw new Error('請輸入訊息內容')
      const common = {
        kind: outboundMode,
        body: interactiveForm.value.body.trim(),
        header: interactiveForm.value.header.trim() || null,
        footer: interactiveForm.value.footer.trim() || null,
      }
      const payload = outboundMode === 'buttons'
        ? {
            ...common,
            buttons: interactiveForm.value.buttons
              .filter((item) => item.id.trim() && item.title.trim())
              .map((item) => ({ id: item.id.trim(), title: item.title.trim() })),
          }
        : {
            ...common,
            button_text: interactiveForm.value.buttonText.trim(),
            sections: [{
              title: interactiveForm.value.sectionTitle.trim(),
              rows: interactiveForm.value.rows
                .filter((item) => item.id.trim() && item.title.trim())
                .map((item) => ({
                  id: item.id.trim(),
                  title: item.title.trim(),
                  description: item.description.trim() || null,
                })),
            }],
          }
      message = await api.post<Message>(
        `/api/conversations/${conversationId}/whatsapp/interactive`,
        payload,
      )
    }
  } catch (error) {
    const text = error instanceof Error ? error.message : 'WhatsApp 消息发送失败'
    setConversationNotice(conversationId, { tone: 'error', text })
    if (selected.value?.id === conversationId) errorMessage.value = text
    return
  } finally {
    channelSending.value = false
  }

  if (!message) return
  upsertSelectedMessage(conversationId, message)
  if (selected.value?.id === conversationId) {
    selected.value.last_message = message.body
    selected.value.last_message_at = message.created_at
    selected.value.last_message_sender = message.sender_type
  }
  await applyLocalMessageActivity(conversationId, message)
  channelComposer.value = null
  if (selected.value?.id === conversationId) await scrollToBottom()

  try {
    await Promise.all([
      refreshList(),
      refreshStats(),
      selected.value?.id === conversationId
        ? loadConversationActions(conversationId)
        : Promise.resolve(),
    ])
  } catch {
    setConversationNotice(conversationId, {
      tone: 'warning',
      text: locale.value === 'zh-TW'
        ? 'WhatsApp 消息已傳送，列表同步稍有延遲'
        : 'WhatsApp 消息已发送，列表同步稍有延迟',
    })
  }
}

function insertQuickReply(item: QuickReply) {
  messageBody.value = item.body
  composerMode.value = 'reply'
  showQuickReplies.value = false
}

async function saveContactProfile() {
  if (!selected.value || savingContact.value) return
  const conversationId = selected.value.id
  const contactId = selected.value.contact.id
  savingContact.value = true
  errorMessage.value = ''
  try {
    const attributes: Record<string, string> = {}
    for (const field of customFields.value) {
      const key = field.key.trim()
      if (key) attributes[key] = field.value.trim()
    }
    const contact = await api.patch<Contact>(`/api/contacts/${contactId}`, {
      display_name: selected.value.contact.display_name,
      language: selected.value.contact.language,
      tags: selected.value.contact.tags,
      custom_attributes: attributes,
    })
    if (selected.value?.id !== conversationId) return
    selected.value.contact = contact
    prepareContactDraft(contact)
    await refreshList()
  } catch (error) {
    if (selected.value?.id !== conversationId) return
    errorMessage.value = error instanceof Error ? error.message : '儲存失敗'
  } finally {
    savingContact.value = false
  }
}

function addTag() {
  if (!selected.value) return
  const value = tagInput.value.trim()
  if (value && !selected.value.contact.tags.includes(value)) {
    selected.value.contact.tags = [...selected.value.contact.tags, value]
    profileDirty.value = true
  }
  tagInput.value = ''
}

function removeTag(value: string) {
  if (!selected.value) return
  selected.value.contact.tags = selected.value.contact.tags.filter((item) => item !== value)
  profileDirty.value = true
}

function addCustomField() {
  customFields.value.push({ key: '', value: '' })
  profileDirty.value = true
}

function changePage(nextPage: number) {
  if (nextPage < 1 || nextPage > totalPages.value) return
  page.value = nextPage
  void refreshList()
}

function replyGroupTranslationTarget(group: ReplyGroup) {
  return group.parts.find(messageNeedsTranslation) || group.primary
}

function replyGroupNeedsTranslation(group: ReplyGroup) {
  return group.parts.some(messageNeedsTranslation)
}

async function loadAiHealth() {
  try {
    const result = await api.get<AiHealth>('/api/health/ai')
    aiHealth.value = {
      configured: Boolean(result.configured),
      status: result.status,
      last_success_at: result.last_success_at || null,
      last_error_code: result.last_error_code || null,
      model: result.model || null,
      in_flight: Math.max(0, Number(result.in_flight) || 0),
    }
    aiHealthEndpointAvailable.value = true
  } catch {
    aiHealthEndpointAvailable.value = false
    aiHealth.value = {
      ...aiHealth.value,
      configured: props.session.integration.openai,
      status: props.session.integration.openai ? 'unknown' : 'unconfigured',
      in_flight: 0,
    }
  }
}

async function simulateInbound() {
  if (simulating.value) return
  simulating.value = true
  try {
    const response = await api.post<{ conversation: Conversation }>('/api/demo/inbound', simulator.value)
    clearTemporaryTranslations()
    selected.value = response.conversation
    prepareContactDraft(response.conversation.contact)
    showSimulator.value = false
    await Promise.all([refreshList(), refreshStats(), loadActivity(response.conversation.id)])
    await scrollToBottom()
  } finally {
    simulating.value = false
  }
}

function scheduleEventRefresh(revealList = false, conversationId?: number) {
  const selectedId = selected.value?.id
  const shouldFollowThread = Boolean(
    conversationId && selectedId === conversationId && isThreadNearBottom(),
  )
  revealListOnNextRefresh ||= revealList
  void syncFromServer().then(async () => {
    if (conversationId && selected.value?.id === conversationId) {
      if (shouldFollowThread) await scrollToBottom()
      else unseenMessageCount.value += 1
    }
    if (revealListOnNextRefresh) {
      revealListOnNextRefresh = false
      await nextTick()
      if (conversationList.value) conversationList.value.scrollTop = 0
    }
  }).catch(() => undefined)
}

function handleInboxEvent(event: MessageEvent<string>) {
  try {
    const payload = JSON.parse(event.data) as {
      type?: string
      activity?: string
      conversation_id?: unknown
      sender_type?: unknown
      handoff_ids?: unknown
    }
    if (payload.type === 'inbox.updated' && Array.isArray(payload.handoff_ids)) {
      const nextHandoffIds = new Set(
        payload.handoff_ids.filter((value): value is number => Number.isInteger(value)),
      )
      const hasNewHandoff = [...nextHandoffIds].some((id) => !activeHandoffIds.has(id))
      if (handoffEventsInitialized && hasNewHandoff) {
        page.value = 1
        revealListOnNextRefresh = true
        void playHandoffChime()
      }
      activeHandoffIds = nextHandoffIds
      handoffEventsInitialized = true
    }
    if (payload.type === 'inbox.updated' && payload.activity === 'initial') return
    const conversationId = Number(payload.conversation_id)
    scheduleEventRefresh(
      revealListOnNextRefresh,
      payload.activity === 'message' && Number.isInteger(conversationId)
        ? conversationId
        : undefined,
    )
    return
  } catch {
    // A malformed optional event payload must not stop normal inbox refreshes.
  }
  scheduleEventRefresh(revealListOnNextRefresh)
}

watch([queueView, statusFilter, priorityFilter, teamFilter, agentFilter, sort], () => {
  page.value = 1
  void refreshList()
})

watch(selectedTemplateId, () => {
  const serialized = JSON.stringify(selectedTemplate.value?.components || [])
  const indexes = [...serialized.matchAll(/\{\{(\d+)\}\}/g)].map((match) => Number(match[1]))
  const count = indexes.length ? Math.max(...indexes) : 0
  templateParameters.value = Array.from(
    { length: count },
    (_, index) => templateParameters.value[index] || '',
  )
})

watch(search, () => {
  window.clearTimeout(searchTimer)
  searchTimer = window.setTimeout(() => {
    page.value = 1
    void refreshList()
  }, 250)
})

onMounted(async () => {
  document.addEventListener('click', closeTranslationMenu)
  document.addEventListener('click', closeConversationMenu)
  document.addEventListener('keydown', handleTranslationMenuKeydown)
  document.addEventListener('keydown', handleConversationMenuKeydown)
  document.addEventListener('keydown', handleActivityDrawerKeydown)
  window.addEventListener('blur', closeTranslationMenu)
  window.addEventListener('blur', closeConversationMenu)
  void loadAiHealth()
  aiHealthTimer = window.setInterval(() => void loadAiHealth(), 30_000)
  try {
    const [teamRows, agentRows, replyRows] = await Promise.all([
      api.get<Team[]>('/api/teams'),
      api.get<Agent[]>('/api/agents'),
      api.get<QuickReply[]>('/api/quick-replies'),
      refreshStats(),
      loadWhatsAppTemplates(),
    ])
    teams.value = teamRows
    agents.value = agentRows
    quickReplies.value = replyRows
    await refreshList(true)
    eventSource = new EventSource('/api/events')
    eventSource.onmessage = handleInboxEvent
    eventSource.onopen = () => {
      realtimeStatus.value = 'connected'
      syncError.value = ''
    }
    eventSource.onerror = () => {
      realtimeStatus.value = 'reconnecting'
    }
    pollTimer = window.setInterval(() => void syncFromServer().catch(() => undefined), 30_000)
  } finally {
    loading.value = false
  }
})

onBeforeUnmount(() => {
  eventSource?.close()
  window.clearInterval(pollTimer)
  window.clearInterval(aiHealthTimer)
  window.clearTimeout(searchTimer)
  document.removeEventListener('click', closeTranslationMenu)
  document.removeEventListener('click', closeConversationMenu)
  document.removeEventListener('keydown', handleTranslationMenuKeydown)
  document.removeEventListener('keydown', handleConversationMenuKeydown)
  document.removeEventListener('keydown', handleActivityDrawerKeydown)
  window.removeEventListener('blur', closeTranslationMenu)
  window.removeEventListener('blur', closeConversationMenu)
})
</script>

<template>
  <div
    class="inbox-layout inbox-v2"
    :class="{ 'has-selection': selected, 'details-open': showDetails }"
  >
    <section class="conversation-column">
      <header class="conversation-panel-header">
        <div>
          <p>Customer Operations</p>
          <h2>{{ t('inbox') }}</h2>
        </div>
        <button
          type="button"
          class="icon-button inbox-notification"
          :class="{ active: queueView === 'unread' }"
          :title="t('unread')"
          @click="queueView = 'unread'"
        >
          <Bell :size="17" />
          <span v-if="stats.unread">{{ stats.unread }}</span>
        </button>
      </header>

      <div class="queue-tabs" aria-label="Inbox views">
        <button
          v-for="tab in queueTabs"
          :key="tab.id"
          :class="{ active: queueView === tab.id }"
          @click="queueView = tab.id"
        >
          <component :is="tab.icon" :size="15" />
          <span>{{ tab.label }}</span>
          <em>{{ tab.count }}</em>
        </button>
      </div>

      <div class="conversation-toolbar">
        <div class="search-box">
          <Search :size="16" />
          <input v-model="search" :placeholder="t('search')" />
        </div>
        <button class="icon-button" :class="{ active: showFilters }" :title="t('status')" @click="showFilters = !showFilters">
          <Filter :size="17" />
        </button>
        <button v-if="session.integration.mode === 'demo'" class="icon-button accent" title="模擬客戶訊息" @click="showSimulator = true">
          <MessageCirclePlus :size="18" />
        </button>
      </div>

      <div class="status-tabs inbox-status-tabs">
        <button v-for="tab in statusTabs" :key="tab.id" :class="{ active: statusFilter === tab.id }" @click="statusFilter = tab.id">
          {{ tab.label }} <span>{{ tab.count }}</span>
        </button>
      </div>

      <div v-if="showFilters" class="inbox-filters">
        <select v-model="priorityFilter" :aria-label="t('priority')">
          <option value="">{{ locale === 'zh-TW' ? '所有客戶等級' : '所有客户等级' }}</option>
          <option v-for="option in customerTierOptions" :key="option.value" :value="option.value">{{ option.label }}</option>
        </select>
        <select v-model="teamFilter" :aria-label="t('team')">
          <option value="">{{ locale === 'zh-TW' ? '所有團隊' : '所有团队' }}</option>
          <option v-for="team in teams" :key="team.id" :value="String(team.id)">{{ team.name }}</option>
        </select>
        <select v-model="agentFilter" :aria-label="t('agent')">
          <option value="">{{ locale === 'zh-TW' ? '所有客服' : '所有客服' }}</option>
          <option v-for="agent in agents" :key="agent.id" :value="String(agent.id)">{{ agent.name }}</option>
        </select>
        <select v-model="sort" aria-label="Sort">
          <option value="newest">{{ locale === 'zh-TW' ? '最新活動' : '最新活动' }}</option>
          <option value="oldest">{{ locale === 'zh-TW' ? '等待最久' : '等待最久' }}</option>
          <option value="priority">{{ locale === 'zh-TW' ? '優先級' : '优先级' }}</option>
        </select>
      </div>

      <div ref="conversationList" class="conversation-list" @scroll.passive="closeConversationMenu">
        <div v-if="loading" class="loading-state compact-state">{{ locale === 'zh-TW' ? '正在載入會話' : '正在加载会话' }}</div>
        <button
          v-for="conversation in conversations"
          v-else
          :key="conversation.id"
          class="conversation-item"
          :class="{ selected: selected?.id === conversation.id, unread: conversation.unread_count > 0 }"
          @click="selectConversation(conversation.id)"
          @contextmenu.prevent.stop="openConversationMenu($event, conversation)"
        >
          <ContactAvatar :contact="conversation.contact" class="contact-avatar" :class="{ urgent: conversation.priority === 'urgent' }">
            <span v-if="conversation.ai_enabled" class="avatar-ai"><Sparkles :size="9" /></span>
          </ContactAvatar>
          <div class="conversation-preview">
            <div class="conversation-name-row">
              <strong>{{ conversation.contact.display_name }}</strong>
              <time>{{ formatListTime(conversation.last_message_at) }}</time>
            </div>
            <p>{{ conversation.last_message }}</p>
            <div class="conversation-meta-row">
              <span :class="['mini-status', conversation.status]">{{ statusLabel[conversation.status] }}</span>
              <span v-if="conversation.assigned_user" class="assignee-label">{{ conversation.assigned_user }}</span>
              <span v-else class="assignee-label unassigned">{{ t('unassignedValue') }}</span>
              <span v-if="conversation.unread_count" class="unread-count">{{ conversation.unread_count }}</span>
            </div>
          </div>
        </button>
        <div v-if="!loading && !conversations.length" class="empty-state compact-state">
          <Inbox :size="25" />
          <span>{{ t('noConversations') }}</span>
        </div>
      </div>

      <div
        v-if="conversationMenu"
        class="conversation-context-menu"
        role="menu"
        :style="{ left: `${conversationMenu.x}px`, top: `${conversationMenu.y}px` }"
        @click.stop
      >
        <p class="conversation-context-heading">
          {{ locale === 'zh-TW' ? '變更狀態' : '更改状态' }}
        </p>
        <button
          v-for="option in conversationStatusOptions"
          :key="option.value"
          type="button"
          role="menuitemradio"
          class="conversation-status-option"
          :class="{ active: conversationMenu.conversation.status === option.value }"
          :aria-checked="conversationMenu.conversation.status === option.value"
          @click="updateConversationStatusFromMenu(option.value)"
        >
          <span class="conversation-status-dot" :class="option.value" />
          <span>{{ option.label }}</span>
          <Check v-if="conversationMenu.conversation.status === option.value" class="conversation-status-check" :size="15" />
        </button>
        <div class="conversation-context-divider" />
        <button type="button" class="danger" role="menuitem" @click="archiveConversationFromMenu">
          <Trash2 :size="15" />
          <span>{{ locale === 'zh-TW' ? '刪除對話' : '删除对话' }}</span>
        </button>
      </div>

      <footer class="conversation-pagination">
        <span>{{ pageDescription }}</span>
        <div>
          <button class="icon-button compact" :disabled="page <= 1" @click="changePage(page - 1)"><ChevronLeft :size="15" /></button>
          <button class="icon-button compact" :disabled="page >= totalPages" @click="changePage(page + 1)"><ChevronRight :size="15" /></button>
        </div>
      </footer>
    </section>

    <section v-if="selected" class="chat-column">
      <header class="chat-header">
        <div class="chat-contact-heading">
          <button class="icon-button mobile-back" title="返回會話列表" @click="selected = null; showDetails = false; showActivityDrawer = false"><ArrowLeft :size="19" /></button>
          <ContactAvatar :contact="selected.contact" class="contact-avatar" eager />
          <div>
            <div class="chat-contact-title">
              <h2>{{ selected.contact.display_name }}</h2>
              <span class="channel-presence" :class="{ online: session.integration.whatsapp }">
                <i />WhatsApp
              </span>
            </div>
            <span>{{ selected.subject || selected.contact.phone }} · {{ selected.assigned_team || t('unassignedValue') }}</span>
          </div>
        </div>
        <div class="chat-header-actions">
          <span :class="['gpt-connection', `health-${aiHealthTone}`]" :title="aiHealthTitle">
            <Bot :size="14" />{{ aiHealthLabel }}
          </span>
          <span :class="['realtime-state', realtimeStatus]" :title="syncError || realtimeLabel">
            <i />{{ realtimeLabel }}
          </span>
          <button v-if="!selected.assigned_user_id" class="claim-button" @click="updateConversation({ assigned_user_id: session.user.id, ai_enabled: false })">
            <UserRoundCheck :size="15" />{{ locale === 'zh-TW' ? '接手' : '接手' }}
          </button>
          <span :class="['status-badge', selected.status]">{{ statusLabel[selected.status] }}</span>
          <button
            type="button"
            class="icon-button detail-toggle"
            :title="locale === 'zh-TW' ? '開啟會話資訊' : '打开会话信息'"
            @click="showDetails = true"
          >
            <PanelRight :size="17" />
          </button>
        </div>
      </header>

      <div ref="thread" class="message-thread grouped-thread" @scroll.passive="handleThreadScroll">
        <template v-for="day in timelineDays" :key="day.key">
          <div class="thread-date"><span>{{ day.label }}</span></div>
          <template v-for="group in day.groups" :key="group.key">
            <div v-if="group.sessionStarted" class="ai-session-divider">
              <span>{{ locale === 'zh-TW' ? '新的 AI 對話階段' : '新的 AI 对话阶段' }}</span>
            </div>
            <article
              :class="[
                'message-row',
                group.primary.sender_type,
                { 'internal-message': group.primary.direction === 'internal' },
              ]"
              :aria-label="group.primary.sender_type === 'ai' ? 'AI 回答' : undefined"
            >
              <ContactAvatar
                v-if="group.primary.sender_type === 'customer'"
                :contact="selected.contact"
                class="message-contact-avatar"
              />
              <div v-if="group.primary.sender_type !== 'customer'" class="message-sender-icon">
                <StickyNote v-if="group.primary.direction === 'internal'" :size="15" />
                <Bot v-else-if="group.primary.sender_type === 'ai'" :size="15" />
                <CircleUserRound v-else :size="15" />
              </div>
              <div class="message-content">
                <div class="message-byline">
                  <strong>{{ group.primary.sender_name || (group.primary.sender_type === 'customer' ? selected.contact.display_name : t('agent')) }}</strong>
                  <span v-if="group.primary.sender_type === 'ai'" class="ai-label">AI</span>
                  <span v-if="group.primary.sender_type === 'ai' && group.sources.length" class="ai-source-count">
                    {{ group.sources.length }} {{ locale === 'zh-TW' ? '個參考來源' : '个参考来源' }}
                  </span>
                  <span v-if="group.primary.direction === 'internal'" class="note-label">{{ t('internalNote') }}</span>
                  <time
                    :datetime="group.primary.created_at"
                    :title="formatFullMessageTime(group.primary.created_at)"
                  >{{ formatMessageTime(group.primary.created_at) }}</time>
                  <span
                    v-if="group.primary.direction === 'outbound'"
                    class="delivery-state"
                    :class="`delivery-${group.primary.delivery_status}`"
                    :title="deliveryLabel[group.primary.delivery_status] || group.primary.delivery_status"
                  >
                    <Clock3 v-if="group.primary.delivery_status === 'pending'" :size="13" />
                    <CircleAlert v-else-if="group.primary.delivery_status === 'failed'" :size="13" />
                    <CheckCheck
                      v-else-if="['delivered', 'read', 'played'].includes(group.primary.delivery_status)"
                      :size="14"
                    />
                    <Check v-else :size="13" />
                    {{ deliveryLabel[group.primary.delivery_status] || group.primary.delivery_status }}
                  </span>
                  <button
                    v-if="group.primary.direction === 'outbound' && group.primary.delivery_status === 'failed'"
                    class="delivery-action retry-action"
                    type="button"
                    :disabled="deliveryActionId !== null"
                    :title="locale === 'zh-TW' ? '重新傳送失敗訊息' : '重新发送失败消息'"
                    @click="retryDelivery(group.primary)"
                  >
                    <RotateCcw :size="12" :class="{ spin: deliveryActionId === group.primary.id }" />
                    {{ locale === 'zh-TW' ? '重試' : '重试' }}
                  </button>
                  <button
                    v-else-if="
                      group.primary.direction === 'outbound'
                        && session.integration.whatsapp_provider === 'evolution'
                        && group.primary.external_id
                        && ['pending', 'sent'].includes(group.primary.delivery_status)
                    "
                    class="delivery-action"
                    type="button"
                    :disabled="deliveryActionId !== null"
                    :title="locale === 'zh-TW' ? '向 WhatsApp 查詢傳送狀態' : '向 WhatsApp 查询发送状态'"
                    @click="reconcileDelivery(group.primary)"
                  >
                    <RefreshCw :size="12" :class="{ spin: deliveryActionId === group.primary.id }" />
                    {{ locale === 'zh-TW' ? '查詢' : '查询' }}
                  </button>
                  <button
                    v-if="replyGroupNeedsTranslation(group)"
                    type="button"
                    class="message-inline-action"
                    @click.stop="openTranslationMenu($event, replyGroupTranslationTarget(group))"
                  >
                    <Languages :size="12" />{{ locale === 'zh-TW' ? '翻譯' : '翻译' }}
                  </button>
                  <span v-if="group.primary.sender_type === 'ai'" class="ai-review-actions">
                    <button
                      type="button"
                      :title="locale === 'zh-TW' ? '複製完整回答' : '复制完整回答'"
                      @click="copyReplyGroup(group)"
                    ><Copy :size="12" /></button>
                    <button
                      type="button"
                      :class="{ active: locallyFlaggedReplyGroups.has(group.key) }"
                      :title="locale === 'zh-TW' ? '僅在目前頁面標記待覆核' : '仅在当前页面标记待复核'"
                      @click="toggleLocalReplyFlag(group)"
                    ><Flag :size="12" /></button>
                  </span>
                </div>
                <div class="message-bubble grouped-reply-bubble">
                  <div
                    :class="[
                      'reply-group-content',
                      {
                        collapsible: shouldCollapseReplyGroup(group),
                        collapsed: shouldCollapseReplyGroup(group) && !isReplyGroupExpanded(group),
                      },
                    ]"
                  >
                    <div
                      v-for="(part, partIndex) in group.parts"
                      :key="part.id"
                      class="reply-part"
                      @contextmenu.prevent.stop="openTranslationMenu($event, part)"
                    >
                      <span v-if="group.parts.length > 1" class="reply-part-label">
                        {{ locale === 'zh-TW' ? '第' : '第' }} {{ part.metadata_json.part_index || partIndex + 1 }} / {{ part.metadata_json.part_count || group.parts.length }} {{ locale === 'zh-TW' ? '段' : '段' }}
                      </span>
                      <MessageBody :body="displayedMessageBody(part)" />
                      <div v-if="part.metadata_json.awaiting_input" class="message-follow-up-state">
                        <MessageCirclePlus :size="13" />
                        <span>{{ locale === 'zh-TW' ? '等待客戶補充：' : '等待客户补充：' }}{{ awaitingInputDescription(part.metadata_json.awaiting_input) }}</span>
                      </div>
                      <div v-if="part.metadata_json.action_failure_reason" class="message-action-error">
                        <CircleAlert :size="13" />
                        <span>{{ part.metadata_json.action_failure_reason }}</span>
                        <code v-if="part.metadata_json.action_error_code">{{ part.metadata_json.action_error_code }}</code>
                      </div>
                      <div
                        v-if="translatingMessageId === part.id || translations[part.id] || translationErrors[part.id]"
                        :class="['message-translation', { error: translationErrors[part.id] }]"
                      >
                        <div class="translation-heading">
                          <Languages :size="13" />
                          <strong>{{ locale === 'zh-TW' ? '中文翻譯' : '中文翻译' }}</strong>
                          <span>{{ locale === 'zh-TW' ? '僅目前頁面顯示' : '仅当前页面显示' }}</span>
                        </div>
                        <p v-if="translatingMessageId === part.id" class="translation-loading"><RefreshCw :size="13" class="spin" />{{ locale === 'zh-TW' ? '正在翻譯…' : '正在翻译…' }}</p>
                        <p v-else-if="translationErrors[part.id]">{{ translationErrors[part.id] }}</p>
                        <MessageBody v-else :body="translations[part.id] || ''" />
                      </div>
                    </div>
                  </div>
                  <button
                    v-if="shouldCollapseReplyGroup(group)"
                    type="button"
                    class="reply-expand-button"
                    :aria-expanded="isReplyGroupExpanded(group)"
                    @click="toggleReplyGroup(group)"
                  >
                    <ChevronUp v-if="isReplyGroupExpanded(group)" :size="14" />
                    <ChevronDown v-else :size="14" />
                    {{ isReplyGroupExpanded(group)
                      ? (locale === 'zh-TW' ? '收起長回答' : '收起长回答')
                      : (locale === 'zh-TW' ? '展開完整回答' : '展开完整回答') }}
                  </button>
                  <div v-if="group.sources.length" class="source-row grouped-sources">
                    <template
                      v-for="(source, sourceIndex) in group.sources"
                      :key="`${source.document_id || source.product_id || sourceIndex}-${sourceIndex}`"
                    >
                      <a
                        v-if="sourceHref(source)"
                        class="source-citation"
                        :href="sourceHref(source) || undefined"
                        target="_blank"
                        rel="noopener noreferrer"
                        :aria-label="`${locale === 'zh-TW' ? '開啟來源' : '打开来源'}：${source.title}`"
                        :title="[locale === 'zh-TW' ? '參考來源' : '参考来源', source.section_path, source.source_updated_at].filter(Boolean).join(' · ')"
                      >
                        <BookOpenText :size="12" />
                        <span>[{{ sourceIndex + 1 }}] {{ source.title }}</span>
                        <small v-if="source.section_path">{{ source.section_path }}</small>
                      </a>
                      <span
                        v-else
                        class="source-citation unavailable"
                        :title="locale === 'zh-TW' ? '此來源沒有可開啟的網址' : '此来源没有可打开的网址'"
                      >
                        <BookOpenText :size="12" />
                        <span>[{{ sourceIndex + 1 }}] {{ source.title }}</span>
                        <small v-if="source.section_path">{{ source.section_path }}</small>
                      </span>
                    </template>
                  </div>
                  <p v-if="locallyFlaggedReplyGroups.has(group.key)" class="local-review-note">
                    <Flag :size="12" />{{ locale === 'zh-TW' ? '目前頁面已標記待覆核；尚未提交伺服器' : '当前页面已标记待复核；尚未提交服务器' }}
                  </p>
                </div>
              </div>
            </article>
          </template>
        </template>
        <button v-if="unseenMessageCount" type="button" class="new-message-jump" @click="scrollToLatest">
          <ChevronDown :size="15" />{{ unseenMessageCount }} {{ locale === 'zh-TW' ? '則新訊息' : '条新消息' }}
        </button>
      </div>

      <div v-if="pendingFollowUp && selected.ai_enabled" class="follow-up-banner">
        <MessageCirclePlus :size="17" />
        <span>
          <strong>{{ locale === 'zh-TW' ? 'AI 正在等待客戶補充' : 'AI 正在等待客户补充' }}</strong>
          <small>{{ awaitingInputDescription() }}</small>
          <small v-if="pendingFollowUp.context">{{ pendingFollowUp.context }}</small>
        </span>
      </div>

      <div v-if="!selected.ai_enabled" class="handoff-banner">
        <UserRoundCheck :size="17" />
        <span>{{ locale === 'zh-TW' ? 'AI 已暫停，目前由人工客服處理' : 'AI 已暂停，当前由人工客服处理' }}</span>
        <small v-if="handoffReason" class="handoff-reason">{{ locale === 'zh-TW' ? '原因：' : '原因：' }}{{ handoffReasonLabel(handoffReason) }}</small>
        <button @click="updateConversation({ ai_enabled: true })">{{ t('restoreAi') }}</button>
      </div>

      <div v-if="visibleActions.length" class="conversation-action-panel">
        <article v-for="item in visibleActions" :key="item.id" :class="item.status">
          <div class="action-state-icon"><CircleAlert v-if="item.status === 'failed'" :size="16" /><ShieldAlert v-else :size="16" /></div>
          <div><strong>{{ actionTitle(item) }}</strong><span>{{ actionDescription(item) }}</span><small>{{ actionMetadata(item) }}</small></div>
          <button
            v-if="item.status === 'failed'"
            type="button"
            class="action-dismiss"
            :aria-label="locale === 'zh-TW' ? '關閉錯誤提示' : '关闭错误提示'"
            :title="locale === 'zh-TW' ? '關閉錯誤提示' : '关闭错误提示'"
            @click="dismissConversationAction(item.id)"
          ><X :size="14" /></button>
          <div v-if="item.status === 'pending_confirmation'" class="action-confirm-controls">
            <button
              v-if="item.requires_identity_verification && !canConfirmAction(item)"
              class="icon-button compact verify-action"
              :title="locale === 'zh-TW' ? '先核驗客戶身份' : '先核验客户身份'"
              @click="openIdentityVerificationModal"
            ><ShieldCheck :size="14" /></button>
            <button
              class="icon-button compact"
              :disabled="actionProcessingId !== null || !canConfirmAction(item)"
              :title="!canConfirmAction(item) ? (locale === 'zh-TW' ? '身份核驗後才可批准' : '身份核验后才可批准') : (locale === 'zh-TW' ? '批准執行' : '批准执行')"
              @click="confirmConversationAction(item)"
            ><Check :size="14" /></button>
            <button class="icon-button compact danger" :disabled="actionProcessingId !== null" :title="locale === 'zh-TW' ? '拒絕' : '拒绝'" @click="rejectConversationAction(item)"><X :size="14" /></button>
          </div>
        </article>
      </div>

      <section class="composer-shell" :class="{ 'note-mode': composerMode === 'note' }">
        <div class="composer-tabs">
          <button :class="{ active: composerMode === 'reply' }" @click="composerMode = 'reply'">
            <MessageSquareText :size="15" />{{ t('reply') }}
          </button>
          <button :class="{ active: composerMode === 'note' }" @click="composerMode = 'note'">
            <StickyNote :size="15" />{{ t('internalNote') }}
          </button>
          <span v-if="composerMode === 'note'">{{ locale === 'zh-TW' ? '不會傳送給客戶' : '不会发送给客户' }}</span>
        </div>
        <form class="composer" @submit.prevent="sendMessage">
          <textarea
            v-model="messageBody"
            rows="2"
            :disabled="selected.status === 'blocked' && composerMode === 'reply'"
            :placeholder="composerMode === 'note' ? t('notePlaceholder') : t('replyPlaceholder')"
            @keydown.ctrl.enter.prevent="sendMessage"
          />
            <div class="composer-actions">
              <div v-if="composerMode === 'reply'" class="channel-message-tools">
                <button type="button" class="composer-tool icon-only" :disabled="!whatsappTemplates.length" :title="locale === 'zh-TW' ? '傳送已批准範本' : '发送已批准模板'" @click="openChannelComposer('template')"><FileCheck2 :size="16" /></button>
                <button type="button" class="composer-tool icon-only" :disabled="!serviceWindowOpen" :title="locale === 'zh-TW' ? '傳送回覆按鈕' : '发送回复按钮'" @click="openChannelComposer('buttons')"><ListChecks :size="16" /></button>
                <button type="button" class="composer-tool icon-only" :disabled="!serviceWindowOpen" :title="locale === 'zh-TW' ? '傳送選項列表' : '发送选项列表'" @click="openChannelComposer('list')"><Rows3 :size="16" /></button>
              </div>
              <div class="quick-reply-anchor">
              <button type="button" class="composer-tool" :class="{ active: showQuickReplies }" @click="showQuickReplies = !showQuickReplies">
                <Zap :size="16" />{{ t('quickReplies') }}
              </button>
              <div v-if="showQuickReplies" class="quick-reply-menu">
                <div class="quick-reply-search"><Search :size="14" /><input v-model="quickReplySearch" :placeholder="t('quickReplyPlaceholder')" /></div>
                <button v-for="item in filteredQuickReplies" :key="item.id" type="button" @click="insertQuickReply(item)">
                  <span><strong>/{{ item.shortcut }}</strong><em>{{ item.language }}</em></span>
                  <b>{{ item.title }}</b>
                  <p>{{ item.body }}</p>
                </button>
                <div v-if="!filteredQuickReplies.length" class="quick-reply-empty">{{ locale === 'zh-TW' ? '沒有符合的快速回覆' : '没有匹配的快捷回复' }}</div>
              </div>
            </div>
            <button class="send-button" type="submit" :disabled="sending || !messageBody.trim()" :title="composerMode === 'note' ? t('addNote') : t('send')">
              <StickyNote v-if="composerMode === 'note'" :size="18" />
              <Send v-else :size="18" />
              <span>{{ sending ? (locale === 'zh-TW' ? '傳送中' : '发送中') : (composerMode === 'note' ? t('addNote') : t('send')) }}</span>
            </button>
          </div>
        </form>
        <p v-if="activeConversationNotice" :class="['conversation-notice', activeConversationNotice.tone]">
          {{ activeConversationNotice.text }}
        </p>
        <p v-if="errorMessage && activeConversationNotice?.text !== errorMessage" class="composer-error">{{ errorMessage }}</p>
      </section>
    </section>

    <aside v-if="selected" class="detail-column">
      <header class="detail-panel-header">
        <h2>{{ locale === 'zh-TW' ? '會話資訊' : '会话信息' }}</h2>
        <div class="detail-header-actions">
          <button
            type="button"
            class="icon-button activity-trigger"
            :title="locale === 'zh-TW' ? '最近活動' : '最近活动'"
            aria-label="查看最近活动"
            @click="openActivityDrawer"
          >
            <History :size="17" />
          </button>
          <button
            type="button"
            class="icon-button detail-close"
            :title="locale === 'zh-TW' ? '收起會話資訊' : '收起会话信息'"
            @click="showDetails = false"
          >
            <X :size="17" />
          </button>
        </div>
      </header>
      <section class="detail-section customer-profile compact-profile">
        <div class="profile-heading">
          <ContactAvatar :contact="selected.contact" class="profile-avatar" eager />
          <div><h3>{{ selected.contact.display_name }}</h3><p>{{ selected.contact.phone }}</p></div>
        </div>
        <label class="field-row stacked profile-name-field">
          <span>{{ locale === 'zh-TW' ? '顯示名稱' : '显示名称' }}</span>
          <input v-model="selected.contact.display_name" @input="profileDirty = true" />
        </label>
        <p class="muted-copy">{{ locale === 'zh-TW' ? `最近識別語言：${selected.contact.language}（AI 依目前訊息判斷）` : `最近识别语言：${selected.contact.language}（AI 按当前消息判断）` }}</p>
      </section>

      <section class="detail-section">
        <h4>{{ locale === 'zh-TW' ? '會話控制' : '会话控制' }}</h4>
        <label class="toggle-row">
          <span><Bot :size="16" />{{ t('ai') }}</span>
          <input type="checkbox" :checked="selected.ai_enabled" @change="updateConversation({ ai_enabled: ($event.target as HTMLInputElement).checked })" />
        </label>
        <label class="field-row">
          <span>{{ t('priority') }}</span>
          <select :value="customerTierPriority(selected.priority)" @change="updateConversation({ priority: ($event.target as HTMLSelectElement).value })">
            <option v-for="option in customerTierOptions" :key="option.value" :value="option.value">{{ option.label }}</option>
          </select>
        </label>
      </section>

      <section v-if="latestAutomationSession" class="detail-section automation-summary">
        <div class="detail-heading-row">
          <h4><ClipboardList :size="14" />{{ automationWorkflowLabel(latestAutomationSession) }}</h4>
          <span :class="['automation-status', latestAutomationSession.status]">
            {{ automationStatusLabel(latestAutomationSession.status) }}
          </span>
        </div>
        <div class="automation-progress-heading">
          <span>{{ locale === 'zh-TW' ? '資料進度' : '资料进度' }}</span>
          <strong>{{ automationProgress }}%</strong>
        </div>
        <div class="automation-progress-track"><span :style="{ width: `${automationProgress}%` }" /></div>
        <div class="automation-field-list">
          <div
            v-for="(field, index) in automationFields"
            :key="field.key || index"
            :class="{
              complete: automationFieldAnswered(field),
              current: latestAutomationSession.status === 'active' && latestAutomationSession.current_step === index,
            }"
          >
            <span class="automation-field-state"><Check v-if="automationFieldAnswered(field)" :size="11" /><em v-else>{{ index + 1 }}</em></span>
            <p><strong>{{ automationFieldPrompt(field) }}</strong><small v-if="automationFieldAnswered(field)">{{ automationAnswer(field) }}</small></p>
          </div>
        </div>
        <p v-if="latestAutomationSession.score !== null" class="automation-score">
          {{ locale === 'zh-TW' ? '評分' : '评分' }} {{ latestAutomationSession.score }}
          <span v-if="latestAutomationSession.grade">· {{ latestAutomationSession.grade }}</span>
        </p>
      </section>

      <section v-if="identitySectionVisible" class="detail-section identity-summary">
        <div class="detail-heading-row">
          <h4><ShieldCheck :size="14" />{{ locale === 'zh-TW' ? '身份核驗' : '身份核验' }}</h4>
          <span :class="['identity-state', { verified: activeIdentityVerification }]">
            {{ activeIdentityVerification ? (locale === 'zh-TW' ? '有效' : '有效') : (locale === 'zh-TW' ? '待核驗' : '待核验') }}
          </span>
        </div>
        <div v-if="activeIdentityVerification" class="identity-verification-detail">
          <strong>{{ activeIdentityVerification.evidence_hint }}</strong>
          <span>{{ activeIdentityVerification.method }} · {{ formatDateTime(activeIdentityVerification.expires_at) }}</span>
        </div>
        <p v-else class="identity-required-copy">
          {{ locale === 'zh-TW' ? '敏感操作需先完成身份核驗。' : '敏感操作需先完成身份核验。' }}
        </p>
        <button class="profile-save-button" @click="openIdentityVerificationModal">
          <ShieldCheck :size="14" />{{ activeIdentityVerification ? (locale === 'zh-TW' ? '重新核驗' : '重新核验') : (locale === 'zh-TW' ? '記錄核驗' : '记录核验') }}
        </button>
      </section>

      <section class="detail-section">
        <h4>{{ t('assignment') }}</h4>
        <label class="field-row stacked">
          <span>{{ t('team') }}</span>
          <select :value="selected.assigned_team_id ?? ''" @change="updateConversation({ assigned_team_id: ($event.target as HTMLSelectElement).value ? Number(($event.target as HTMLSelectElement).value) : null })">
            <option value="">{{ t('unassignedValue') }}</option>
            <option v-for="team in teams" :key="team.id" :value="team.id">{{ team.name }}</option>
          </select>
        </label>
        <label class="field-row stacked">
          <span>{{ t('agent') }}</span>
          <select :value="selected.assigned_user_id ?? ''" @change="updateConversation({ assigned_user_id: ($event.target as HTMLSelectElement).value ? Number(($event.target as HTMLSelectElement).value) : null })">
            <option value="">{{ t('unassignedValue') }}</option>
            <option v-for="agent in agents" :key="agent.id" :value="agent.id">{{ agent.name }}</option>
          </select>
        </label>
      </section>

      <section class="detail-section profile-editor">
        <h4><Tag :size="13" />{{ t('tags') }}</h4>
        <div class="profile-tags editable-tags">
          <button v-for="tag in selected.contact.tags" :key="tag" title="移除標籤" @click="removeTag(tag)">{{ tag }}<X :size="11" /></button>
          <span v-if="!selected.contact.tags.length" class="muted-tag">{{ t('noTags') }}</span>
        </div>
        <div class="tag-input-row"><input v-model="tagInput" :placeholder="t('addTag')" @keydown.enter.prevent="addTag" /><button class="icon-button compact" @click="addTag"><Plus :size="14" /></button></div>
      </section>

      <section class="detail-section profile-editor">
        <div class="detail-heading-row"><h4>{{ t('customFields') }}</h4><button class="text-button" @click="addCustomField"><Plus :size="12" />{{ locale === 'zh-TW' ? '新增' : '新增' }}</button></div>
        <div class="custom-fields">
          <div v-for="(field, index) in customFields" :key="index">
            <input v-model="field.key" :placeholder="locale === 'zh-TW' ? '欄位名稱' : '字段名'" @input="profileDirty = true" />
            <input v-model="field.value" :placeholder="locale === 'zh-TW' ? '內容' : '内容'" @input="profileDirty = true" />
            <button class="icon-button compact" title="刪除" @click="customFields.splice(index, 1); profileDirty = true"><X :size="13" /></button>
          </div>
          <p v-if="!customFields.length">{{ locale === 'zh-TW' ? '尚未新增自訂欄位' : '尚未添加自定义字段' }}</p>
        </div>
        <button class="profile-save-button" :disabled="savingContact" @click="saveContactProfile"><Check :size="14" />{{ t('save') }}</button>
      </section>

      <section class="detail-section service-window">
        <h4>{{ t('serviceWindow') }}</h4>
        <div><Clock3 :size="17" /><span>{{ t('remaining') }} {{ serviceWindow }}</span></div>
        <div v-if="selected.priority === 'high' || selected.priority === 'urgent'" class="risk-line">
          <ShieldAlert :size="17" /><span>{{ priorityLabel[selected.priority] }}</span>
        </div>
      </section>

    </aside>

    <button
      v-if="selected && showDetails"
      type="button"
      class="detail-panel-backdrop"
      :aria-label="locale === 'zh-TW' ? '收起會話資訊' : '收起会话信息'"
      @click="showDetails = false"
    />

    <button
      v-if="selected && showActivityDrawer"
      type="button"
      class="activity-drawer-backdrop"
      aria-label="关闭最近活动"
      @click="closeActivityDrawer"
    />

    <aside
      v-if="selected && showActivityDrawer"
      class="activity-drawer"
      role="dialog"
      aria-modal="true"
      aria-labelledby="activity-drawer-title"
    >
      <header class="activity-drawer-header">
        <div>
          <h2 id="activity-drawer-title">{{ locale === 'zh-TW' ? '最近活動' : '最近活动' }}</h2>
          <p>{{ selected.contact.display_name }} · #{{ selected.id }}</p>
        </div>
        <button
          type="button"
          class="icon-button"
          :title="locale === 'zh-TW' ? '關閉最近活動' : '关闭最近活动'"
          :aria-label="locale === 'zh-TW' ? '關閉最近活動' : '关闭最近活动'"
          @click="closeActivityDrawer"
        >
          <X :size="18" />
        </button>
      </header>

      <div class="activity-drawer-content">
        <div v-if="activityLoading" class="activity-skeleton" aria-label="正在載入活動記錄">
          <div v-for="index in 5" :key="index"><span /><p><b /><i /></p></div>
        </div>

        <div v-else-if="activityError" class="activity-drawer-state error">
          <CircleAlert :size="24" />
          <strong>{{ locale === 'zh-TW' ? '活動記錄載入失敗' : '活动记录加载失败' }}</strong>
          <p>{{ activityError }}</p>
          <button type="button" @click="reloadActivity"><RefreshCw :size="14" />{{ locale === 'zh-TW' ? '重新載入' : '重新加载' }}</button>
        </div>

        <div v-else-if="!activity.length" class="activity-drawer-state">
          <History :size="25" />
          <strong>{{ locale === 'zh-TW' ? '暫時沒有活動記錄' : '暂时没有活动记录' }}</strong>
        </div>

        <div v-else class="activity-drawer-list">
          <article v-for="item in activity" :key="item.id" :class="activityTone(item)">
            <span class="activity-event-icon"><Activity :size="14" /></span>
            <div>
              <strong>{{ activityText(item) }}</strong>
              <p>{{ item.user_name || 'RelayDesk' }}</p>
              <time :title="formatActivityTime(item.created_at)">{{ formatRelativeActivityTime(item.created_at) }}</time>
            </div>
          </article>
        </div>
      </div>
    </aside>

    <section v-if="!selected && !loading" class="inbox-empty-main">
      <Inbox :size="32" />
      <h2>{{ t('selectConversation') }}</h2>
    </section>

    <Transition name="modal">
    <div v-if="showSimulator" class="modal-backdrop" @click.self="showSimulator = false">
      <form class="modal-panel simulator-modal" @submit.prevent="simulateInbound">
        <div class="modal-heading">
          <div><p class="section-kicker">Local demo</p><h2>模擬客戶訊息</h2></div>
          <button type="button" class="icon-button" title="關閉" @click="showSimulator = false"><X :size="19" /></button>
        </div>
        <div class="form-grid two-columns">
          <label><span>客戶姓名</span><input v-model="simulator.display_name" required /></label>
          <label><span>手機號碼</span><input v-model="simulator.phone" required /></label>
        </div>
        <label><span>訊息內容</span><textarea v-model="simulator.body" rows="4" required /></label>
        <div class="preset-row">
          <button type="button" @click="simulator.body = '請問你們的退貨期限是多久？'">知識問答</button>
          <button type="button" @click="simulator.body = '幫我查詢訂單 ORD-1001'">訂單查詢</button>
          <button type="button" @click="simulator.body = '我要投訴，請轉人工客服'">轉人工</button>
        </div>
        <div class="modal-actions">
          <button type="button" class="secondary-button" @click="showSimulator = false">取消</button>
          <button class="primary-button" type="submit" :disabled="simulating"><Sparkles :size="17" />{{ simulating ? 'Agent 處理中' : '傳送並執行 Agent' }}</button>
        </div>
      </form>
    </div>
    </Transition>

    <Transition name="modal">
    <div v-if="showIdentityVerification" class="modal-backdrop" @click.self="closeIdentityVerificationModal">
      <form class="modal-panel small-modal identity-verification-modal" @submit.prevent="verifyIdentity">
        <div class="modal-heading">
          <div><p class="section-kicker">Security check</p><h2>{{ locale === 'zh-TW' ? '記錄身份核驗' : '记录身份核验' }}</h2></div>
          <button type="button" class="icon-button" :title="locale === 'zh-TW' ? '關閉' : '关闭'" @click="closeIdentityVerificationModal"><X :size="19" /></button>
        </div>
        <label>
          <span>{{ locale === 'zh-TW' ? '核驗方式' : '核验方式' }}</span>
          <select v-model="identityForm.method" required>
            <option value="order_details">{{ locale === 'zh-TW' ? '訂單資料核對' : '订单资料核对' }}</option>
            <option value="registered_phone">{{ locale === 'zh-TW' ? '登記電話核對' : '登记电话核对' }}</option>
            <option value="email_otp">Email OTP</option>
            <option value="sms_otp">SMS OTP</option>
            <option value="staff_review">{{ locale === 'zh-TW' ? '人工覆核' : '人工复核' }}</option>
          </select>
        </label>
        <label>
          <span>{{ locale === 'zh-TW' ? '核驗憑據' : '核验凭据' }}</span>
          <input v-model="identityForm.evidence_reference" type="password" minlength="3" maxlength="500" autocomplete="new-password" required />
        </label>
        <label>
          <span>{{ locale === 'zh-TW' ? '稽核提示' : '审计提示' }}</span>
          <input v-model="identityForm.evidence_hint" maxlength="120" :placeholder="locale === 'zh-TW' ? '例如：電話末四碼已匹配' : '例如：电话末四码已匹配'" />
        </label>
        <label>
          <span>{{ locale === 'zh-TW' ? '有效時間' : '有效时间' }}</span>
          <select v-model.number="identityForm.expires_minutes">
            <option :value="15">15 {{ locale === 'zh-TW' ? '分鐘' : '分钟' }}</option>
            <option :value="30">30 {{ locale === 'zh-TW' ? '分鐘' : '分钟' }}</option>
            <option :value="60">60 {{ locale === 'zh-TW' ? '分鐘' : '分钟' }}</option>
            <option :value="120">120 {{ locale === 'zh-TW' ? '分鐘' : '分钟' }}</option>
          </select>
        </label>
        <p class="identity-security-note"><ShieldCheck :size="14" />{{ locale === 'zh-TW' ? '僅保存不可逆摘要，不保存憑據原文。' : '仅保存不可逆摘要，不保存凭据原文。' }}</p>
        <p v-if="errorMessage" class="composer-error">{{ errorMessage }}</p>
        <div class="modal-actions">
          <button type="button" class="secondary-button" @click="closeIdentityVerificationModal">{{ locale === 'zh-TW' ? '取消' : '取消' }}</button>
          <button class="primary-button" type="submit" :disabled="verifyingIdentity || !identityForm.evidence_reference.trim()"><ShieldCheck :size="16" />{{ verifyingIdentity ? (locale === 'zh-TW' ? '核驗中' : '核验中') : (locale === 'zh-TW' ? '確認核驗' : '确认核验') }}</button>
        </div>
      </form>
    </div>
    </Transition>

    <Transition name="modal">
    <div v-if="channelComposer" class="modal-backdrop" @click.self="channelComposer = null">
      <form class="modal-panel channel-message-modal" @submit.prevent="sendChannelMessage">
        <div class="modal-heading">
          <div><p class="section-kicker">WhatsApp</p><h2>{{ channelComposer === 'template' ? (locale === 'zh-TW' ? '傳送範本' : '发送模板') : channelComposer === 'buttons' ? (locale === 'zh-TW' ? '回覆按鈕' : '回复按钮') : (locale === 'zh-TW' ? '選項列表' : '选项列表') }}</h2></div>
          <button type="button" class="icon-button" :title="locale === 'zh-TW' ? '關閉' : '关闭'" @click="channelComposer = null"><X :size="19" /></button>
        </div>

        <template v-if="channelComposer === 'template'">
          <label><span>{{ locale === 'zh-TW' ? '已批准範本' : '已批准模板' }}</span><select v-model="selectedTemplateId" required><option v-for="item in whatsappTemplates" :key="item.id" :value="item.id">{{ item.name }} · {{ item.language }}</option></select></label>
          <div v-if="selectedTemplate" class="selected-template-summary"><span :class="['template-status', selectedTemplate.status.toLowerCase()]">{{ selectedTemplate.status }}</span><strong>{{ selectedTemplate.category }}</strong><small>{{ selectedTemplate.language }}</small></div>
          <div v-if="templateParameters.length" class="template-parameter-grid">
            <label v-for="(_, index) in templateParameters" :key="index"><span>{{ locale === 'zh-TW' ? '參數' : '参数' }} {{ index + 1 }}</span><input v-model="templateParameters[index]" required /></label>
          </div>
        </template>

        <template v-else>
          <div class="form-grid two-columns"><label><span>{{ locale === 'zh-TW' ? '標題' : '标题' }}</span><input v-model="interactiveForm.header" maxlength="60" /></label><label><span>{{ locale === 'zh-TW' ? '頁尾' : '页尾' }}</span><input v-model="interactiveForm.footer" maxlength="60" /></label></div>
          <label><span>{{ locale === 'zh-TW' ? '訊息內容' : '消息内容' }}</span><textarea v-model="interactiveForm.body" rows="3" maxlength="1024" required /></label>
          <template v-if="channelComposer === 'buttons'">
            <div class="interactive-editor-heading"><strong>{{ locale === 'zh-TW' ? '按鈕' : '按钮' }}</strong><button type="button" class="text-button" :disabled="interactiveForm.buttons.length >= 3" @click="addInteractiveItem"><Plus :size="13" />{{ locale === 'zh-TW' ? '新增' : '新增' }}</button></div>
            <div class="interactive-option-list"><div v-for="(button, index) in interactiveForm.buttons" :key="index"><input v-model="button.title" maxlength="20" required /><input v-model="button.id" maxlength="256" required /><button type="button" class="icon-button compact danger" title="刪除" @click="interactiveForm.buttons.splice(index, 1)"><X :size="13" /></button></div></div>
          </template>
          <template v-else>
            <div class="form-grid two-columns"><label><span>{{ locale === 'zh-TW' ? '開啟按鈕' : '打开按钮' }}</span><input v-model="interactiveForm.buttonText" maxlength="20" required /></label><label><span>{{ locale === 'zh-TW' ? '區段標題' : '分组标题' }}</span><input v-model="interactiveForm.sectionTitle" maxlength="24" required /></label></div>
            <div class="interactive-editor-heading"><strong>{{ locale === 'zh-TW' ? '列表選項' : '列表选项' }}</strong><button type="button" class="text-button" :disabled="interactiveForm.rows.length >= 10" @click="addInteractiveItem"><Plus :size="13" />{{ locale === 'zh-TW' ? '新增' : '新增' }}</button></div>
            <div class="interactive-option-list list-options"><div v-for="(row, index) in interactiveForm.rows" :key="index"><input v-model="row.title" maxlength="24" required /><input v-model="row.description" maxlength="72" :placeholder="locale === 'zh-TW' ? '說明' : '说明'" /><input v-model="row.id" maxlength="200" required /><button type="button" class="icon-button compact danger" title="刪除" @click="interactiveForm.rows.splice(index, 1)"><X :size="13" /></button></div></div>
          </template>
        </template>

        <div class="modal-actions"><button type="button" class="secondary-button" @click="channelComposer = null">{{ locale === 'zh-TW' ? '取消' : '取消' }}</button><button class="primary-button" type="submit" :disabled="channelSending"><Send :size="16" />{{ channelSending ? (locale === 'zh-TW' ? '正在傳送' : '正在发送') : (locale === 'zh-TW' ? '傳送' : '发送') }}</button></div>
      </form>
    </div>
    </Transition>

    <Teleport to="body">
      <div
        v-if="translationMenu"
        class="message-context-menu"
        :style="{ left: `${translationMenu.x}px`, top: `${translationMenu.y}px` }"
        role="menu"
        @click.stop
      >
        <button
          type="button"
          role="menuitem"
          :disabled="!messageNeedsTranslation(translationMenu.message) || translatingMessageId !== null"
          @click="translateContextMessage"
        >
          <Languages :size="16" />
          <span>
            <strong>{{ translations[translationMenu.message.id] ? '重新翻譯成繁體中文' : '翻譯成繁體中文' }}</strong>
            <small>{{ messageNeedsTranslation(translationMenu.message) ? '只在目前頁面顯示' : '此訊息不是英文回答' }}</small>
          </span>
        </button>
        <button
          v-if="translations[translationMenu.message.id] || translationErrors[translationMenu.message.id]"
          type="button"
          role="menuitem"
          @click="hideContextTranslation"
        >
          <EyeOff :size="16" />
          <span><strong>隱藏翻譯</strong><small>保留原始訊息</small></span>
        </button>
      </div>
    </Teleport>
  </div>
</template>
