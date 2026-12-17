/**
 * Local DSH workflow tools over `$DSH_HOME/storages/llm-usage.jsonl`.
 * No external dependencies: the profile can load this bundle directly.
 */
import { existsSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

export const name = 'dsh-workflow-tools'
export const inject = ['tools']

function dshHome() {
  return process.env.DSH_HOME ?? join(homedir(), '.dsh')
}

function usageLogPath() {
  return join(dshHome(), 'storages', 'llm-usage.jsonl')
}

function pricesPath() {
  return join(dshHome(), 'usage-prices.json')
}

function loadSamples(since, provider) {
  const file = usageLogPath()
  if (!existsSync(file)) return []
  const samples = []
  for (const raw of readFileSync(file, 'utf8').split(/\r?\n/)) {
    const line = raw.replace(/^\uFEFF/, '').trim()
    if (line.length === 0) continue
    try {
      const sample = JSON.parse(line)
      if (typeof sample.provider !== 'string' || typeof sample.model !== 'string') continue
      if (since !== undefined && String(sample.startedAt ?? '').slice(0, 10) < since) continue
      if (provider !== undefined && sample.provider !== provider) continue
      samples.push(sample)
    } catch {
      // Ignore malformed or partially written usage lines.
    }
  }
  return samples
}

function aggregate(samples) {
  const totals = { requests: 0, errors: 0, input: 0, output: 0, total: 0, durationMs: 0 }
  const byKey = new Map()
  for (const sample of samples) {
    totals.requests += 1
    if (sample.failureCode !== undefined || sample.outcome === 'error' || sample.outcome === 'aborted') totals.errors += 1
    totals.input += sample.usage?.inputTokens ?? 0
    totals.output += sample.usage?.outputTokens ?? 0
    totals.total += sample.usage?.totalTokens ?? 0
    totals.durationMs += Number(sample.durationMs) || 0
    const key = `${sample.provider}/${sample.model}`
    if (!byKey.has(key)) byKey.set(key, { key, requests: 0, errors: 0, input: 0, output: 0, total: 0, durationMs: 0 })
    const bucket = byKey.get(key)
    bucket.requests += 1
    if (sample.failureCode !== undefined || sample.outcome === 'error' || sample.outcome === 'aborted') bucket.errors += 1
    bucket.input += sample.usage?.inputTokens ?? 0
    bucket.output += sample.usage?.outputTokens ?? 0
    bucket.total += sample.usage?.totalTokens ?? 0
    bucket.durationMs += Number(sample.durationMs) || 0
  }
  return { totals, rows: [...byKey.values()].sort((a, b) => b.total - a.total) }
}

function loadPrices() {
  const file = pricesPath()
  if (!existsSync(file)) return {}
  try { return JSON.parse(readFileSync(file, 'utf8')) } catch { return {} }
}

function costOf(rows) {
  const prices = loadPrices()
  let total = 0
  let priced = 0
  for (const row of rows) {
    const price = prices[row.key]
    if (price === undefined) continue
    priced += 1
    total += (row.input * Number(price.inputPerMillion ?? 0) + row.output * Number(price.outputPerMillion ?? 0)) / 1_000_000
  }
  return priced === 0 ? undefined : total
}

function argString(args, key) {
  if (typeof args !== 'object' || args === null) return undefined
  const value = args[key]
  return typeof value === 'string' && value.length > 0 ? value : undefined
}

function argNumber(args, key) {
  if (typeof args !== 'object' || args === null) return undefined
  const value = args[key]
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function textOutput(text) {
  return {
    schema: { type: 'string' },
    render: (_args, value) => [{ type: 'text', text: typeof value === 'string' ? value : String(value) }],
  }
}

const parametersBase = {
  type: 'object',
  properties: {
    since: { type: 'string', description: 'Optional inclusive lower bound YYYY-MM-DD (UTC).' },
  },
  additionalProperties: false,
}

export function apply(ctx) {
  const disposers = [
    ctx.tools.register({
      name: 'usage_summary',
      description: 'Summarize local DSH LLM usage from $DSH_HOME/storages/llm-usage.jsonl: request/error counts and token totals by provider and model, with optional cost from usage-prices.json. Use since=YYYY-MM-DD to filter by UTC start date.',
      parameters: {
        ...parametersBase,
        properties: {
          ...parametersBase.properties,
          provider: { type: 'string', description: 'Optional provider route key filter.' },
        },
      },
      output: textOutput(),
      async execute(args) {
        const samples = loadSamples(argString(args, 'since'), argString(args, 'provider'))
        const { totals, rows } = aggregate(samples)
        if (samples.length === 0) return 'No usage samples recorded yet.'
        const lines = [
          `requests=${totals.requests} errors=${totals.errors} input=${totals.input} output=${totals.output} total=${totals.total}`,
        ]
        for (const row of rows) {
          const avg = row.requests === 0 ? 0 : Math.round(row.durationMs / row.requests)
          lines.push(`- ${row.key}: requests=${row.requests} errors=${row.errors} tokens=${row.total} avgMs=${avg}`)
        }
        const cost = costOf(rows)
        if (cost !== undefined) lines.push(`estimated cost: $${cost.toFixed(4)}`)
        return lines.join('\n')
      },
    }),
    ctx.tools.register({
      name: 'activity_digest',
      description: 'Produce a compact digest of recent local LLM activity: per-day request/token totals, busiest provider/model routes, and the latest failures. Optionally filter from since=YYYY-MM-DD; limit defaults to 20 latest samples considered.',
      parameters: {
        ...parametersBase,
        properties: {
          ...parametersBase.properties,
          limit: { type: 'number', description: 'Optional positive number of most recent samples to include (default 20).' },
        },
      },
      output: textOutput(),
      async execute(args) {
        const samples = loadSamples(argString(args, 'since'))
        const limit = Math.max(1, Math.trunc(argNumber(args, 'limit') ?? 20))
        const recent = samples.slice(-limit)
        if (recent.length === 0) return 'No recent activity recorded.'
        const byDay = new Map()
        for (const sample of recent) {
          const day = String(sample.startedAt ?? 'unknown').slice(0, 10)
          if (!byDay.has(day)) byDay.set(day, { requests: 0, total: 0, errors: 0 })
          const bucket = byDay.get(day)
          bucket.requests += 1
          bucket.total += sample.usage?.totalTokens ?? 0
          if (sample.failureCode !== undefined || sample.outcome === 'error' || sample.outcome === 'aborted') bucket.errors += 1
        }
        const lines = [`recent samples: ${recent.length}`]
        for (const [day, bucket] of [...byDay.entries()].sort((a, b) => b[0].localeCompare(a[0]))) {
          lines.push(`- ${day}: requests=${bucket.requests} errors=${bucket.errors} tokens=${bucket.total}`)
        }
        const failures = recent.filter(sample => sample.failureCode !== undefined || sample.outcome === 'error' || sample.outcome === 'aborted').slice(-5)
        if (failures.length > 0) {
          lines.push('latest failures:')
          for (const failure of failures) {
            const keys = Array.isArray(failure.failedKeyRefs) && failure.failedKeyRefs.length > 0
              ? ` keys=${failure.failedKeyRefs.join(',')}`
              : ''
            lines.push(`- ${failure.startedAt ?? 'unknown'} ${failure.provider}/${failure.model}: ${failure.failureCode ?? failure.outcome}${keys}`)
          }
        }
        return lines.join('\n')
      },
    }),
    ctx.tools.register({
      name: 'budget_check',
      description: 'Check local LLM usage against optional maxTokens and maxCost budgets. Returns OK or the exceeded budget lines. Optionally filter from since=YYYY-MM-DD.',
      parameters: {
        ...parametersBase,
        properties: {
          ...parametersBase.properties,
          maxTokens: { type: 'number', description: 'Optional maximum total tokens.' },
          maxCost: { type: 'number', description: 'Optional maximum estimated cost in USD (requires usage-prices.json).' },
        },
      },
      output: textOutput(),
      async execute(args) {
        const samples = loadSamples(argString(args, 'since'))
        const { totals, rows } = aggregate(samples)
        const maxTokens = argNumber(args, 'maxTokens')
        const maxCost = argNumber(args, 'maxCost')
        const cost = costOf(rows)
        const warnings = []
        if (maxTokens !== undefined && totals.total > maxTokens) {
          warnings.push(`token budget exceeded: ${totals.total} > ${maxTokens}`)
        }
        if (maxCost !== undefined && cost !== undefined && cost > maxCost) {
          warnings.push(`cost budget exceeded: $${cost.toFixed(4)} > $${maxCost.toFixed(4)}`)
        }
        if (warnings.length === 0) {
          return `OK: tokens=${totals.total}${cost === undefined ? '' : ` cost=$${cost.toFixed(4)}`}${maxTokens === undefined ? '' : ` maxTokens=${maxTokens}`}${maxCost === undefined ? '' : ` maxCost=$${maxCost.toFixed(4)}`}`
        }
        return `BUDGET WARNING\n${warnings.join('\n')}`
      },
    }),
  ]
  ctx.effect(() => () => { for (const dispose of disposers) dispose() })
}
