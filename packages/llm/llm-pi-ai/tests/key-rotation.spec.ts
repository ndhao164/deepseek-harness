import { afterEach, describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime from '@deepseek-ai/dsh-llm'
import * as LlmPiAi from '@deepseek-ai/dsh-llm-pi-ai'
import { resolveProfiles, type PiAiProviderProfile } from '../src/config.ts'
import { assemble } from './assemble.ts'
import { memoryAuth } from './auth-double.ts'
import { closeMockServers, mockServer, textEvents } from './mock-server.ts'

afterEach(async () => {
  vi.unstubAllEnvs()
  await closeMockServers()
})

async function harness(
  baseURL: string,
  profile: Omit<PiAiProviderProfile, 'baseURL'> = { apiKeyEnv: 'PI_KEY_A', apiKeyEnvs: ['PI_KEY_B'] },
): Promise<Context> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(LlmPiAi, {
    providers: { deepseek: { baseURL, ...profile } },
  })
  return ctx
}

/** One rejected provider response, as pi-ai's openai-completions transport renders it. */
const rejected = (status: number, message: string) => ({
  status,
  body: JSON.stringify({ error: { message } }),
})

describe('provider key pool configuration', () => {
  it('resolves apiKeyEnv first and then every distinct apiKeyEnvs reference in order', () => {
    const profile = resolveProfiles({
      deepseek: { apiKeyEnv: 'PI_KEY_A', apiKeyEnvs: ['PI_KEY_B', 'PI_KEY_A', 'PI_KEY_C'] },
    }).get('deepseek')
    expect(profile?.apiKeyEnv).toBe('PI_KEY_A')
    expect(profile?.apiKeyRefs).toEqual(['PI_KEY_A', 'PI_KEY_B', 'PI_KEY_C'])
  })

  it('accepts apiKeyEnvs without apiKeyEnv and validates every reference', () => {
    const profile = resolveProfiles({
      deepseek: { apiKeyEnvs: ['PI_KEY_A', 'PI_KEY_B'] },
    }).get('deepseek')
    expect(profile?.apiKeyEnv).toBe('PI_KEY_A')
    expect(profile?.apiKeyRefs).toEqual(['PI_KEY_A', 'PI_KEY_B'])
    expect(() => resolveProfiles({ deepseek: { apiKeyEnvs: ['PI_KEY_A', 'not-a-var!'] } }))
      .toThrow(/must match/)
  })
})

describe('provider key rotation', () => {
  it('rotates from a rejected key to the next configured key and keeps the healthy key', async () => {
    vi.stubEnv('PI_KEY_A', 'key-a')
    vi.stubEnv('PI_KEY_B', 'key-b')
    const server = await mockServer([
      rejected(401, 'invalid api key'),
      { events: textEvents },
      { events: textEvents },
    ])
    const ctx = await harness(server.url)

    const first = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(first.finish).toEqual({ kind: 'stop' })
    expect(first.message.content).toEqual([{ type: 'text', text: 'hello' }])
    expect(server.headers.map(headers => headers.authorization)).toEqual(['Bearer key-a', 'Bearer key-b'])

    const second = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(second.finish).toEqual({ kind: 'stop' })
    expect(server.headers.map(headers => headers.authorization)).toEqual([
      'Bearer key-a', 'Bearer key-b', 'Bearer key-b',
    ])
  })

  it('walks past auth, quota, and rate-limit failures until one key succeeds', async () => {
    vi.stubEnv('PI_KEY_A', 'key-a')
    vi.stubEnv('PI_KEY_B', 'key-b')
    vi.stubEnv('PI_KEY_C', 'key-c')
    vi.stubEnv('PI_KEY_D', 'key-d')
    const server = await mockServer([
      rejected(401, 'invalid api key'),
      rejected(429, 'insufficient_quota'),
      rejected(429, 'rate limit exceeded'),
      { events: textEvents },
    ])
    const ctx = await harness(server.url, {
      apiKeyEnvs: ['PI_KEY_A', 'PI_KEY_B', 'PI_KEY_C', 'PI_KEY_D'],
    })

    const result = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(result.finish).toEqual({ kind: 'stop' })
    expect(server.headers.map(headers => headers.authorization)).toEqual([
      'Bearer key-a', 'Bearer key-b', 'Bearer key-c', 'Bearer key-d',
    ])
  })

  it('rotates past a 502 bad gateway to the next key without waiting for retry backoff', async () => {
    vi.stubEnv('PI_KEY_A', 'key-a')
    vi.stubEnv('PI_KEY_B', 'key-b')
    const server = await mockServer([
      rejected(502, 'Bad gateway. Please try again later.'),
      { events: textEvents },
    ])
    const ctx = await harness(server.url)

    const result = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(result.finish).toEqual({ kind: 'stop' })
    expect(server.headers.map(headers => headers.authorization)).toEqual(['Bearer key-a', 'Bearer key-b'])
  })

  it('cycles from the next key on later calls when every key is rejected', async () => {
    vi.stubEnv('PI_KEY_A', 'key-a')
    vi.stubEnv('PI_KEY_B', 'key-b')
    const server = await mockServer([
      rejected(401, 'key a rejected'),
      rejected(401, 'key b rejected'),
      { events: textEvents },
    ])
    const ctx = await harness(server.url)

    const exhausted = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(exhausted.finish).toMatchObject({ kind: 'error', failure: { code: 'AUTH' } })
    expect(server.headers.map(headers => headers.authorization)).toEqual(['Bearer key-a', 'Bearer key-b'])

    // Rotation state is preserved after the exhausted call: the next call retries the pool.
    const recovered = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(recovered.finish).toEqual({ kind: 'stop' })
    expect(server.headers.map(headers => headers.authorization)).toEqual([
      'Bearer key-a', 'Bearer key-b', 'Bearer key-a',
    ])
  })

  it('returns a request-level failure without rotating keys', async () => {
    vi.stubEnv('PI_KEY_A', 'key-a')
    vi.stubEnv('PI_KEY_B', 'key-b')
    const server = await mockServer([
      rejected(400, 'invalid_request_error'),
      { events: textEvents },
    ])
    const ctx = await harness(server.url)

    const result = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(result.finish).toMatchObject({ kind: 'error', failure: { code: 'INVALID_REQUEST' } })
    expect(server.headers.map(headers => headers.authorization)).toEqual(['Bearer key-a'])
  })

  it('skips unset references when another configured key resolves', async () => {
    vi.stubEnv('PI_KEY_A', '')
    vi.stubEnv('PI_KEY_B', 'key-b')
    const server = await mockServer([{ events: textEvents }])
    const ctx = await harness(server.url)

    const result = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(result.finish).toEqual({ kind: 'stop' })
    expect(server.headers.map(headers => headers.authorization)).toEqual(['Bearer key-b'])
  })

  it('fails with MISSING_CREDENTIAL before any request when no configured key resolves', async () => {
    vi.stubEnv('PI_KEY_A', '')
    vi.stubEnv('PI_KEY_B', '')
    const server = await mockServer([{ events: textEvents }])
    const ctx = await harness(server.url)

    const result = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(result.finish).toMatchObject({ kind: 'error', failure: { code: 'MISSING_CREDENTIAL' } })
    expect(server.requests).toHaveLength(0)
  })

  it('reports one usage sample for a completed stream without exposing credentials', async () => {
    vi.stubEnv('PI_TEST_KEY', 'test-key')
    const server = await mockServer([{ events: textEvents }])
    const samples: LlmPiAi.LlmUsageSample[] = []
    const adapter = new LlmPiAi.PiAiAdapter({
      profiles: () => resolveProfiles({ deepseek: { apiKeyEnv: 'PI_TEST_KEY', baseURL: server.url } }),
      resolveApiKey: () => Promise.resolve('test-key'),
      auth: memoryAuth(),
      onUsage: (sample) => { samples.push(sample) },
    })
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    ctx.llm.registerAdapter(['deepseek'], adapter)

    const result = await assemble(ctx, { model: 'deepseek-flash', messages: [] })
    expect(result.finish).toEqual({ kind: 'stop' })
    expect(samples).toHaveLength(1)
    expect(samples[0]).toMatchObject({
      provider: 'deepseek',
      model: 'deepseek-flash',
      outcome: 'stop',
      usage: { inputTokens: 3, outputTokens: 1, totalTokens: 4 },
    })
    expect(samples[0]?.durationMs).toBeGreaterThanOrEqual(0)
    expect(JSON.stringify(samples[0])).not.toContain('test-key')
  })

  it('falls back to a configured provider/model after the primary key pool is exhausted', async () => {
    vi.stubEnv('PI_KEY_A', 'key-a')
    vi.stubEnv('PI_KEY_B', 'key-b')
    const server = await mockServer([
      rejected(401, 'invalid api key'),
      { events: textEvents },
    ])
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(LlmPiAi, {
      providers: {
        primary: {
          apiKeyEnv: 'PI_KEY_A',
          api: 'openai-completions',
          baseURL: server.url,
          models: [{ id: 'm' }],
          fallbackModels: [{ provider: 'backup', model: 'm' }],
        },
        backup: {
          apiKeyEnv: 'PI_KEY_B',
          api: 'openai-completions',
          baseURL: server.url,
          models: [{ id: 'm' }],
        },
      },
    })
    const result = await assemble(ctx, { provider: 'primary', model: 'm', messages: [] })
    expect(result.finish).toEqual({ kind: 'stop' })
    expect(server.headers.map(headers => headers.authorization)).toEqual(['Bearer key-a', 'Bearer key-b'])
  })
})
