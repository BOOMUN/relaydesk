<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ body: string }>()

type InlineToken = {
  type: 'text' | 'strong' | 'emphasis' | 'strike' | 'code' | 'link'
  text: string
  href?: string
}

type MessageLine = {
  kind: 'blank' | 'text' | 'bullet' | 'numbered' | 'quote'
  marker?: string
  tokens: InlineToken[]
}

const inlinePattern = /(\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|_([^_\n]+)_|~([^~\n]+)~|`([^`\n]+)`|(https?:\/\/[^\s<]+))/giu
const trailingUrlPunctuation = /[),.!?;:\]}，。！？；：）】]+$/u

function safeHttpUrl(value: string) {
  try {
    const url = new URL(value)
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null
  } catch {
    return null
  }
}

function appendBareUrl(tokens: InlineToken[], value: string) {
  const trailing = value.match(trailingUrlPunctuation)?.[0] || ''
  const candidate = trailing ? value.slice(0, -trailing.length) : value
  const href = safeHttpUrl(candidate)
  if (href) tokens.push({ type: 'link', text: candidate, href })
  else tokens.push({ type: 'text', text: candidate })
  if (trailing) tokens.push({ type: 'text', text: trailing })
}

function parseInline(value: string) {
  const tokens: InlineToken[] = []
  let cursor = 0
  inlinePattern.lastIndex = 0
  for (const match of value.matchAll(inlinePattern)) {
    const index = match.index ?? 0
    if (index > cursor) tokens.push({ type: 'text', text: value.slice(cursor, index) })
    if (match[2] && match[3]) {
      const href = safeHttpUrl(match[3])
      tokens.push(href
        ? { type: 'link', text: match[2], href }
        : { type: 'text', text: match[1] })
    } else if (match[4]) {
      tokens.push({ type: 'strong', text: match[4] })
    } else if (match[5]) {
      tokens.push({ type: 'strong', text: match[5] })
    } else if (match[6]) {
      tokens.push({ type: 'emphasis', text: match[6] })
    } else if (match[7]) {
      tokens.push({ type: 'strike', text: match[7] })
    } else if (match[8]) {
      tokens.push({ type: 'code', text: match[8] })
    } else if (match[9]) {
      appendBareUrl(tokens, match[9])
    }
    cursor = index + match[0].length
  }
  if (cursor < value.length) tokens.push({ type: 'text', text: value.slice(cursor) })
  return tokens.length ? tokens : [{ type: 'text', text: value } satisfies InlineToken]
}

const lines = computed<MessageLine[]>(() => props.body.replace(/\r\n?/g, '\n').split('\n').map((raw) => {
  if (!raw.trim()) return { kind: 'blank', tokens: [] }
  const bullet = raw.match(/^\s*[•*-]\s+(.*)$/u)
  if (bullet) return { kind: 'bullet', marker: '•', tokens: parseInline(bullet[1]) }
  const numbered = raw.match(/^\s*(\d+[.)])\s+(.*)$/u)
  if (numbered) return { kind: 'numbered', marker: numbered[1], tokens: parseInline(numbered[2]) }
  const quote = raw.match(/^\s*>\s?(.*)$/u)
  if (quote) return { kind: 'quote', tokens: parseInline(quote[1]) }
  return { kind: 'text', tokens: parseInline(raw) }
}))
</script>

<template>
  <div class="formatted-message">
    <template v-for="(line, lineIndex) in lines" :key="lineIndex">
      <div v-if="line.kind === 'blank'" class="message-line-spacer" aria-hidden="true" />
      <p v-else :class="['message-line', `message-line-${line.kind}`]">
        <span v-if="line.marker" class="message-list-marker">{{ line.marker }}</span>
        <span class="message-line-content">
          <template v-for="(token, tokenIndex) in line.tokens" :key="tokenIndex">
            <strong v-if="token.type === 'strong'">{{ token.text }}</strong>
            <em v-else-if="token.type === 'emphasis'">{{ token.text }}</em>
            <del v-else-if="token.type === 'strike'">{{ token.text }}</del>
            <code v-else-if="token.type === 'code'">{{ token.text }}</code>
            <a
              v-else-if="token.type === 'link'"
              :href="token.href"
              target="_blank"
              rel="noopener noreferrer"
            >{{ token.text }}</a>
            <span v-else>{{ token.text }}</span>
          </template>
        </span>
      </p>
    </template>
  </div>
</template>
