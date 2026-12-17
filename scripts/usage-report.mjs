#!/usr/bin/env node
/**
 * Summarize the local LLM usage log written by `llm-pi-ai` and render a
 * standalone HTML usage dashboard.
 *
 * Log format: one JSON object per stream in `$DSH_HOME/storages/llm-usage.jsonl`:
 *   { provider, model, startedAt, durationMs, usage?: { inputTokens, outputTokens,
 *     totalTokens, cacheReadTokens?, cacheWriteTokens? }, outcome?, failureCode? }
 *
 * Optional price file `$DSH_HOME/usage-prices.json`:
 *   { "provider/model": { "inputPerMillion": 0.5, "outputPerMillion": 1.5 } }
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

function argValue(argv, flag) {
  const index = argv.indexOf(flag)
  if (index < 0) return undefined
  const value = argv[index + 1]
  if (value === undefined || value.startsWith('--')) throw new Error(`${flag} needs a value`)
  return value
}

function escapeHtml(value) {
  return String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')
}

function formatNumber(value) {
  return Number(value).toLocaleString('en-US')
}

function formatCost(value) {
  return value === undefined ? '-' : `$${value.toFixed(4)}`
}

function emptyBucket() {
  return { requests: 0, errors: 0, input: 0, output: 0, total: 0, durationMs: 0 }
}

function addSample(bucket, sample) {
  bucket.requests += 1
  if (sample.failureCode !== undefined || sample.outcome === 'error' || sample.outcome === 'aborted') bucket.errors += 1
  bucket.input += sample.usage?.inputTokens ?? 0
  bucket.output += sample.usage?.outputTokens ?? 0
  bucket.total += sample.usage?.totalTokens ?? 0
  bucket.durationMs += Number(sample.durationMs) || 0
}

function main() {
  const home = process.env.DSH_HOME ?? path.join(os.homedir(), '.dsh')
  const argv = process.argv.slice(2)
  if (argv.includes('--help') || argv.includes('-h')) {
    console.log('Usage: node scripts/usage-report.mjs [--log <jsonl>] [--html <out.html>] [--prices <json>] [--since <YYYY-MM-DD>]')
    return
  }
  const logPath = argValue(argv, '--log') ?? path.join(home, 'storages', 'llm-usage.jsonl')
  const htmlPath = argValue(argv, '--html') ?? path.join(home, 'usage-dashboard.html')
  const pricesPath = argValue(argv, '--prices') ?? path.join(home, 'usage-prices.json')
  const since = argValue(argv, '--since')
  const maxTokens = argValue(argv, '--max-tokens') === undefined ? undefined : Number(argValue(argv, '--max-tokens'))
  const maxCost = argValue(argv, '--max-cost') === undefined ? undefined : Number(argValue(argv, '--max-cost'))
  const samples = []
  if (fs.existsSync(logPath)) {
    for (const line of fs.readFileSync(logPath, 'utf8').split(/\r?\n/)) {
      const normalized = line.replace(/^\uFEFF/, '')
      if (normalized.trim().length === 0) continue
      try {
        const sample = JSON.parse(normalized)
        if (typeof sample.provider !== 'string' || typeof sample.model !== 'string') continue
        if (since !== undefined && String(sample.startedAt ?? '').slice(0, 10) < since) continue
        samples.push(sample)
      } catch {
        // Ignore a partially written or malformed usage line.
      }
    }
  }
  let prices = {}
  if (fs.existsSync(pricesPath)) {
    try { prices = JSON.parse(fs.readFileSync(pricesPath, 'utf8')) } catch { prices = {} }
  }
  const totals = emptyBucket()
  const byProvider = new Map()
  const byDay = new Map()
  const keyHealth = new Map()
  for (const sample of samples) {
    addSample(totals, sample)
    const key = `${sample.provider}/${sample.model}`
    if (!byProvider.has(key)) byProvider.set(key, { ...emptyBucket(), key })
    addSample(byProvider.get(key), sample)
    const day = String(sample.startedAt ?? 'unknown').slice(0, 10)
    if (!byDay.has(day)) byDay.set(day, { ...emptyBucket(), day })
    addSample(byDay.get(day), sample)
    for (const ref of Array.isArray(sample.keyAttempts) ? sample.keyAttempts : []) {
      const key = `${sample.provider}:${ref}`
      if (!keyHealth.has(key)) keyHealth.set(key, { key, attempts: 0, failures: 0, lastFailureAt: undefined })
      keyHealth.get(key).attempts += 1
    }
    for (const ref of Array.isArray(sample.failedKeyRefs) ? sample.failedKeyRefs : []) {
      const key = `${sample.provider}:${ref}`
      if (!keyHealth.has(key)) keyHealth.set(key, { key, attempts: 0, failures: 0, lastFailureAt: undefined })
      const row = keyHealth.get(key)
      row.failures += 1
      row.lastFailureAt = sample.startedAt
    }
  }
  const providerRows = [...byProvider.values()].sort((left, right) => right.total - left.total).map((row) => {
    const price = prices[row.key]
    const cost = price === undefined
      ? undefined
      : (row.input * Number(price.inputPerMillion ?? 0) + row.output * Number(price.outputPerMillion ?? 0)) / 1_000_000
    return { ...row, cost }
  })
  const dayRows = [...byDay.values()].sort((left, right) => right.day.localeCompare(left.day))
  const keyRows = [...keyHealth.values()].sort((left, right) => right.failures - left.failures || right.attempts - left.attempts)
  const totalCost = providerRows.every(row => row.cost === undefined)
    ? undefined
    : providerRows.reduce((sum, row) => sum + (row.cost ?? 0), 0)
  const budgetWarnings = []
  if (maxTokens !== undefined && totals.total > maxTokens) {
    budgetWarnings.push(`token budget exceeded: ${totals.total} > ${maxTokens}`)
  }
  if (maxCost !== undefined && totalCost !== undefined && totalCost > maxCost) {
    budgetWarnings.push(`cost budget exceeded: $${totalCost.toFixed(4)} > $${maxCost.toFixed(4)}`)
  }

  console.log(`usage log: ${logPath}`)
  console.log(`requests=${totals.requests} errors=${totals.errors} input=${totals.input} output=${totals.output} total=${totals.total}`)
  for (const row of providerRows) {
    const avg = row.requests === 0 ? 0 : Math.round(row.durationMs / row.requests)
    console.log(`  ${row.key.padEnd(48)} req=${row.requests} err=${row.errors} tokens=${row.total} avgMs=${avg} cost=${formatCost(row.cost)}`)
  }
  for (const row of keyRows) {
    console.log(`  key ${row.key.padEnd(44)} attempts=${row.attempts} failures=${row.failures}${row.lastFailureAt === undefined ? '' : ` lastFailure=${row.lastFailureAt}`}`)
  }
  for (const warning of budgetWarnings) console.log(`  WARNING: ${warning}`)

  const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DSH Usage Dashboard</title>
<style>
:root{color-scheme:dark}body{margin:0;background:#111318;color:#e6e8ee;font:14px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:32px 0 10px;color:#aeb6c8}
.meta{color:#8b93a7;font-size:12px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:20px}
.card{background:#191d26;border:1px solid #2a3040;border-radius:10px;padding:14px}.card b{display:block;font-size:22px;margin-top:4px}
table{width:100%;border-collapse:collapse;background:#191d26;border:1px solid #2a3040;border-radius:10px;overflow:hidden}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #252b39}th{color:#8b93a7;font-weight:500;font-size:12px}
th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:0}.err{color:#ff8f8f}
</style></head><body><main>
<h1>DSH Usage Dashboard</h1>
<div class="meta">generated ${escapeHtml(new Date().toISOString())} · log ${escapeHtml(logPath)}${since === undefined ? '' : ` · since ${escapeHtml(since)}`}</div>
${budgetWarnings.length === 0 ? '' : `<p class="err"><b>Budget warning:</b> ${escapeHtml(budgetWarnings.join('; '))}</p>`}
<div class="cards">
<div class="card">Requests<b>${formatNumber(totals.requests)}</b></div>
<div class="card">Errors<b class="${totals.errors > 0 ? 'err' : ''}">${formatNumber(totals.errors)}</b></div>
<div class="card">Total tokens<b>${formatNumber(totals.total)}</b></div>
<div class="card">Input tokens<b>${formatNumber(totals.input)}</b></div>
<div class="card">Output tokens<b>${formatNumber(totals.output)}</b></div>
</div>
<h2>By provider / model</h2>
<table><thead><tr><th>Provider / model</th><th>Requests</th><th>Errors</th><th>Input</th><th>Output</th><th>Total</th><th>Avg ms</th><th>Cost</th></tr></thead><tbody>
${providerRows.length === 0 ? '<tr><td colspan="8">No usage recorded yet.</td></tr>' : providerRows.map(row => `<tr><td>${escapeHtml(row.key)}</td><td>${formatNumber(row.requests)}</td><td class="${row.errors > 0 ? 'err' : ''}">${formatNumber(row.errors)}</td><td>${formatNumber(row.input)}</td><td>${formatNumber(row.output)}</td><td>${formatNumber(row.total)}</td><td>${formatNumber(row.requests === 0 ? 0 : Math.round(row.durationMs / row.requests))}</td><td>${formatCost(row.cost)}</td></tr>`).join('')}
</tbody></table>
<h2>By day</h2>
<table><thead><tr><th>Day (UTC)</th><th>Requests</th><th>Errors</th><th>Total tokens</th></tr></thead><tbody>
${dayRows.length === 0 ? '<tr><td colspan="4">No usage recorded yet.</td></tr>' : dayRows.map(row => `<tr><td>${escapeHtml(row.day)}</td><td>${formatNumber(row.requests)}</td><td class="${row.errors > 0 ? 'err' : ''}">${formatNumber(row.errors)}</td><td>${formatNumber(row.total)}</td></tr>`).join('')}
</tbody></table>
<h2>Key health</h2>
<table><thead><tr><th>Provider:key ref</th><th>Attempts</th><th>Failures</th><th>Last failure</th></tr></thead><tbody>
${keyRows.length === 0 ? '<tr><td colspan="4">No key attempts recorded yet.</td></tr>' : keyRows.map(row => `<tr><td>${escapeHtml(row.key)}</td><td>${formatNumber(row.attempts)}</td><td class="${row.failures > 0 ? 'err' : ''}">${formatNumber(row.failures)}</td><td>${escapeHtml(row.lastFailureAt ?? '-')}</td></tr>`).join('')}
</tbody></table>
</main></body></html>`
  fs.mkdirSync(path.dirname(htmlPath), { recursive: true })
  fs.writeFileSync(htmlPath, html, 'utf8')
  console.log(`dashboard: ${htmlPath}`)
  if (budgetWarnings.length > 0) process.exitCode = 2
}

try {
  main()
} catch (error) {
  console.error(`usage-report: ${error instanceof Error ? error.message : String(error)}`)
  process.exit(1)
}
