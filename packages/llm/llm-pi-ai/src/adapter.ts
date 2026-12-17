/**
 * Generic pi-ai-backed implementation of the Harness LLM seam.
 *
 * Each resolution produces one **immutable** snapshot — the profiles plus a
 * `Models` collection holding the `Provider` each route built — and an
 * operation captures a whole snapshot before its first `await`. A
 * configuration change builds a *new* collection rather than mutating the one
 * in use, because `Models.streamSimple()` is lazy: it resolves the provider
 * when the stream is first consumed, which is after the credential await, so a
 * mutated collection would let a request that started under one configuration
 * finish under another — or fail with a provider that no longer exists. This is
 * what makes the seam's per-step call freeze (`llm.prepareCall()`) hold all the
 * way down: switching models mid-reply takes effect on the next step, never
 * inside the one in flight.
 *
 * A route naming a credential reference still resolves it through the harness
 * seam and passes it as the request's `apiKey` option, which pi-ai treats as
 * the highest-priority auth override — that is what keeps the fail-loud
 * reference semantics. Everything that override does not cover reaches pi-ai
 * through the collection's own auth: the credential store holds the records a
 * login wrote and a refresh rotates, and the auth context answers the ambient
 * questions a provider asks while resolving. Both are stable across snapshots,
 * so a configuration change rebuilds the collection without forgetting who is
 * signed in.
 *
 * @module dsh-llm-pi-ai/adapter
 */

import type {
  Api,
  AuthContext,
  CredentialStore,
  Model,
  Models,
  ModelThinkingLevel,
  MutableModels,
  ProviderResponse,
  SimpleStreamOptions,
  ThinkingLevel,
} from '@earendil-works/pi-ai'
import { estimateTextAndImageContentTokens } from '@earendil-works/pi-ai/utils/estimate'
import {
  attributionHeaders,
  contentHasImage,
  LlmAdapter,
  LlmError,
  offloadedImageText,
  requestImageHandleText,
  textOnlyImageText,
} from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  ImageAttachmentAccess,
  LlmImageRequestPricing,
  LlmFailure,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  PreparedAdapterCall,
  ReasoningEffortId as ReasoningEffortIdType,
  ResolvedRetryPolicy,
  StreamChunk,
  TokenUsage,
  ToolSchema,
} from '@deepseek-ai/dsh-llm'
import type { AttachmentStore, ImageAttachmentRef } from '@deepseek-ai/dsh-attachment'
import { brandString } from '@deepseek-ai/dsh-brand'
import { idleWatchdog, timeoutOf } from '@deepseek-ai/dsh-timeout'
import type { ResolvedPiAiProviderProfile } from './config.ts'
import { requestImageTarget, toPiContext } from './context.ts'
import { resolveImageRequestBudget } from './image-policy.ts'
import { conversationUpdates, createModels, getSupportedThinkingLevels } from './models.ts'
import { toStreamChunks } from './stream.ts'
import { bindThinkingToPrefix } from './prefix-binding.ts'
import type { PrefixDigests } from './prefix-binding.ts'
import type { PiAiRequestHeaderContext } from './types.ts'

/**
 * Initially active declaration added to an Anthropic request whose projected
 * tools are all deferred, because Anthropic rejects a tool list without one.
 */
const ANTHROPIC_TOOL_UPDATE_PLACEHOLDER: ToolSchema = {
  name: 'DeferredToolPlaceholder',
  description: 'Reserved placeholder that keeps deferred tool loading active; never call this tool.',
  parameters: { type: 'object', properties: {} },
}

/** One resolution's frozen view: the profiles and the collection built from them. */
interface PiAiSnapshot {
  /** The resolved profiles this collection was built from, used as its identity. */
  profiles: ReadonlyMap<string, ResolvedPiAiProviderProfile>
  /** Providers for exactly those profiles; never mutated once published. */
  models: Models
}

/** Constructor options for {@link PiAiAdapter}: the two resolution hooks the plugin owns. */
export interface PiAiAdapterOptions {
  /** Current validated profiles by provider route; called once per operation. */
  profiles: () => ReadonlyMap<string, ResolvedPiAiProviderProfile>
  /**
   * Resolve the credential for one already-resolved profile; called once per
   * stream call and frozen for that call, and by `listModels`, which offers no
   * models while it throws `MISSING_CREDENTIAL`. `undefined` defers to the route's own
   * pi-ai auth, which for an installed catalog route is its provider-native
   * ambient discovery; the plugin allows that only for a profile naming no
   * credential at all, because a named reference that misses throws `LlmError`
   * `MISSING_CREDENTIAL` rather than falling back.
   */
  resolveApiKey: (provider: string, profile: ResolvedPiAiProviderProfile) => Promise<string | undefined>
  /**
   * Resolve every credential for one route in rotation order, or `undefined`
   * to defer to the route's pi-ai auth. When provided, a key-specific failure
   * before any chunk is emitted moves the route to the next credential; the
   * healthy credential stays selected for later calls. Omission falls back to
   * {@link resolveApiKey}.
   */
  resolveApiKeys?: (provider: string, profile: ResolvedPiAiProviderProfile) => Promise<readonly string[] | undefined>
  /**
   * How every collection this adapter builds resolves auth the request-level
   * `apiKey` override does not cover. Required rather than optional: a
   * collection built without them gets pi-ai's in-memory default store, which
   * is empty at every boot and discarded on every configuration change, so a
   * route whose only method is a login would report itself unconfigured on
   * every request no matter how often the human signed in.
   */
  auth: PiAiAuthInjection
  /**
   * Synchronously prepare this call's headers before SDK dispatch. The input
   * contains a fresh copy of profile headers; attribution is enforced afterward.
   * Omission preserves profile headers. Throws fail the call with REQUEST_HEADERS
   * before inference I/O. Do not retain or mutate headers after returning.
   * Non-TypeError messages become public diagnostics and must exclude secrets;
   * TypeError details and non-Error values are replaced with safe guidance.
   * @param request - immutable routing metadata from the prepared call.
   * @param headers - request-owned headers initialized from the profile.
   * @returns headers to pass to pi-ai after applying Harness attribution.
   */
  prepareHeaders?: (request: PiAiRequestHeaderContext, headers: Headers) => Headers
  /** Resolve the optional durable attachment service at request time. */
  resolveAttachments?: () => AttachmentStore | undefined
  /** Bridge one attachment reference into the current model-tool execution world. */
  resolveImageAccess?: (attachments: AttachmentStore, ref: ImageAttachmentRef) => ImageAttachmentAccess | undefined
  /**
   * Observe one assistant history message degrading to provider-neutral
   * conversion because its stored replay state is unusable by this build.
   */
  onReplayDegrade?: (detail: { provider: string; model: string; reason: string }) => void
  /**
   * Observe one request that sent replayed assistant messages without their
   * signed Anthropic thinking because the request prefix changed or was never
   * recorded. Stale messages stay omitted, so later requests of the
   * conversation report them again.
   */
  onThinkingOmitted?: (detail: { provider: string; model: string; count: number }) => void
  /**
   * Observe one completed model stream for local usage accounting. The record
   * never contains prompt text or credentials; callback failures do not affect
   * the stream.
   */
  onUsage?: (sample: LlmUsageSample) => void
}

/** One completed model stream's provider, timing, token usage, and terminal outcome. */
export interface LlmUsageSample {
  /** Route key selected for the call. */
  provider: string
  /** Model id selected for the call. */
  model: string
  /** UTC start timestamp, ISO-8601. */
  startedAt: string
  /** Wall-clock stream duration in milliseconds. */
  durationMs: number
  /** Final usage chunk reported by the provider, when one arrived. */
  usage?: TokenUsage
  /** Terminal finish reason kind, when one arrived. */
  outcome?: string
  /** Failure code of an error finish or thrown adapter failure, when one occurred. */
  failureCode?: string
  /** Credential reference names tried during this stream, in attempt order. */
  keyAttempts?: string[]
  /** Credential reference names that failed during this stream, in failure order. */
  failedKeyRefs?: string[]
}

/** The two auth injectables a pi-ai collection is built with. */
export interface PiAiAuthInjection {
  /** Durable storage for credentials pi-ai itself writes: logins, and the refreshes it runs under its own lock. */
  credentials: CredentialStore
  /** Ambient lookups a provider performs while resolving its own auth. */
  authContext: AuthContext
}

/** Copy profile stream knobs into pi-ai's common option vocabulary. */
function profileOptions(
  profile: ResolvedPiAiProviderProfile,
  reasoning: ModelThinkingLevel | undefined,
  apiKey: string | undefined,
): SimpleStreamOptions {
  const enabledReasoning: ThinkingLevel | undefined = reasoning === 'off' ? undefined : reasoning
  return {
    ...apiKey === undefined ? {} : { apiKey },
    ...enabledReasoning === undefined ? {} : { reasoning: enabledReasoning },
    ...profile.thinkingBudgets === undefined ? {} : { thinkingBudgets: profile.thinkingBudgets },
    ...profile.cacheRetention === undefined ? {} : { cacheRetention: profile.cacheRetention },
    ...profile.transport === undefined ? {} : { transport: profile.transport },
    ...profile.timeoutMs === undefined ? {} : { timeoutMs: profile.timeoutMs },
    ...profile.websocketConnectTimeoutMs === undefined ? {} : { websocketConnectTimeoutMs: profile.websocketConnectTimeoutMs },
    // The agent recovery layer owns visible attempts; one adapter call is one SDK attempt.
    maxRetries: 0,
  }
}

/** Failure codes that identify the credential's account or an upstream availability failure. */
const KEY_ROTATION_CODES: ReadonlySet<string> = new Set(['AUTH', 'QUOTA', 'RATE_LIMIT', 'INVALID_CREDENTIAL', 'SERVER'])

/** HTTP statuses that identify a credential's account or an upstream availability failure. */
const KEY_ROTATION_STATUSES: ReadonlySet<number> = new Set([401, 402, 403, 429, 502])

/** Whether one provider failure should move the route to its next configured credential. */
function rotatesCredential(failure: Pick<LlmFailure, 'code' | 'status'>): boolean {
  return KEY_ROTATION_CODES.has(failure.code)
    || (failure.status !== undefined && KEY_ROTATION_STATUSES.has(failure.status))
}

/**
 * The profile default this exact model can actually take, for DESCRIBING it.
 * A configured level the model does not support yields none rather than
 * throwing: `resolveModel` builds the model catalog, and a catalog that fails
 * takes its whole provider out of every picker — so one mis-set profile field
 * would hide every model on the route, including the ones that support the
 * level. The request path still refuses, which is where a bad configuration
 * belongs: describing what a model can do must not fail because a deployment
 * asked it for something it cannot.
 * @param model - the resolved model descriptor.
 * @param effort - the profile's configured level.
 * @returns the level when this model supports it, otherwise undefined.
 */
function describableReasoningLevel(
  model: Model<Api>,
  effort: ReasoningEffortIdType | ModelThinkingLevel,
): ModelThinkingLevel | undefined {
  return getSupportedThinkingLevels(model).some(level => level === effort)
    ? effort as ModelThinkingLevel
    : undefined
}

/**
 * The level a request that names no effort runs at, when the profile
 * configures none. pi-ai has no level for "the provider's own default": it
 * treats a request without an effort as `off`, and each protocol decides what
 * that sends, as the profile's `reasoningEfforts` field documents. A model
 * without `off` has no such level to report and so has no default.
 * @param model - the resolved model descriptor.
 * @returns `off` when this model supports it, otherwise undefined.
 */
function impliedReasoningLevel(model: Model<Api>): ModelThinkingLevel | undefined {
  return getSupportedThinkingLevels(model).find(level => level === 'off')
}

/** Validate an explicit Harness/profile effort without invoking pi-ai's clamp. */
function resolveReasoningLevel(
  model: Model<Api>,
  effort: ReasoningEffortIdType | ModelThinkingLevel | undefined,
): ModelThinkingLevel | undefined {
  if (effort === undefined) return undefined
  const supported = getSupportedThinkingLevels(model)
  if (supported.some(level => level === effort)) return effort as ModelThinkingLevel
  throw new LlmError(
    `pi-ai provider "${model.provider}" model "${model.id}" does not support reasoning effort "${effort}"`,
    'UNSUPPORTED_REASONING_EFFORT',
  )
}

/**
 * Selectable reasoning efforts for one model, or nothing at all.
 *
 * A model that carries no reasoning metadata — every hand-declared one, and
 * every catalog model pi-ai marks as non-reasoning — is reported by pi-ai as
 * supporting the single level `off`. Passing that through would offer a control
 * that cannot do what it says: `off` is translated to *omitting* the reasoning
 * option, which for such a model is byte-for-byte the same request as naming no
 * effort — so a provider whose own default is to think would keep thinking with
 * `off` selected. Omitting `reasoning` entirely is the seam's way of saying the
 * capability is unavailable, which leaves the surface offering only the
 * provider's default.
 * @param model - the resolved model descriptor.
 * @param defaultLevel - the profile's configured effort, or the level a request that names none runs at.
 * @returns the `reasoning` field, or an empty object when none can be offered.
 */
function reasoningInfo(
  model: Model<Api>,
  defaultLevel: ModelThinkingLevel | undefined,
): Pick<LlmResolvedModelInfo, 'reasoning'> | Record<string, never> {
  if (!model.reasoning) return {}
  const levels = getSupportedThinkingLevels(model)
  return {
    reasoning: {
      efforts: levels.map(level => ({
        id: brandString<ReasoningEffortIdType>(level),
        name: `${level.charAt(0).toUpperCase()}${level.slice(1)}`,
      })),
      ...defaultLevel === undefined ? {} : { defaultEffort: brandString<ReasoningEffortIdType>(defaultLevel) },
    },
  }
}

/** Native header TypeErrors can echo credentials; other plugin errors own their public message. */
function requestHeaderDiagnostic(error: unknown): string {
  if (error instanceof TypeError) {
    return 'TypeError during header preparation; check the contributing plugin\'s header names, values, and configuration'
  }
  return error instanceof Error
    ? error.message
    : 'the contributing plugin threw a non-Error value; throw an Error with a safe diagnostic'
}

/** Prepare request-owned headers without allowing contributors to replace attribution. */
function requestHeaders(
  configured: Readonly<Record<string, string>> | undefined,
  options: GenerateOptions<string>,
  baseURL: string,
  prepare: PiAiAdapterOptions['prepareHeaders'],
): Record<string, string> {
  try {
    const initial = new Headers()
    // Profile aliases overwrite case-insensitively; the Headers constructor appends them.
    for (const [name, value] of Object.entries(configured ?? {})) initial.set(name, value)
    const request: PiAiRequestHeaderContext = Object.freeze({
      provider: options.provider,
      model: options.model,
      baseURL,
      ...options.sessionId === undefined ? {} : { sessionId: options.sessionId },
      ...options.purpose === undefined ? {} : { purpose: options.purpose },
    })
    const headers = prepare === undefined ? initial : prepare(request, initial)
    for (const [name, value] of Object.entries(attributionHeaders())) headers.set(name, value)
    return Object.fromEntries(headers)
  } catch (error) {
    throw new LlmError(
      `pi-ai request header preparation failed for provider "${options.provider}": ${requestHeaderDiagnostic(error)}`,
      'REQUEST_HEADERS', { cause: error },
    )
  }
}

/**
 * pi-ai-backed multi-provider adapter. Each operation reads the current
 * profiles, so a configuration change reaches the next request without a
 * restart; model descriptors come from the collection those profiles built.
 */
export class PiAiAdapter extends LlmAdapter {
  private snapshot: PiAiSnapshot | undefined
  private readonly keyCursors = new Map<string, number>()

  constructor(private readonly config: PiAiAdapterOptions) {
    super()
  }

  override imageRequestPricing(provider: string, model: string): LlmImageRequestPricing | undefined {
    const snapshot = this.current()
    const selected = snapshot.models.getModel(provider, model)
    if (selected === undefined) return undefined
    if (!selected.input.includes('image')) {
      return { priceImages: images => images.map(({ attachment }) => ({ visualTokens: 0, text: textOnlyImageText(attachment) })) }
    }
    const budget = resolveImageRequestBudget(selected, this.profileOf(snapshot, provider))
    // pi-ai counts image occurrences independently of their encoded bytes.
    const visualTokens = estimateTextAndImageContentTokens([{ type: 'image', mimeType: 'image/png', data: '' }])
    return {
      priceImages: (images) => {
        const attachments = this.config.resolveAttachments?.()
        return images.map(({ attachment, offloaded }) => {
          const access = attachments === undefined ? undefined : this.config.resolveImageAccess?.(attachments, attachment)
          if (offloaded) return { visualTokens: 0, text: offloadedImageText(attachment, access) }
          const target = requestImageTarget(attachment, budget)
          return { visualTokens, text: requestImageHandleText(attachment, target, access) }
        })
      },
    }
  }

  override imageRequestTarget(provider: string, model: string, image: ImageAttachmentRef) {
    const snapshot = this.current()
    const selected = this.modelOf(snapshot, provider, model)
    const profile = this.profileOf(snapshot, provider)
    return requestImageTarget(image, resolveImageRequestBudget(selected, profile))
  }

  /**
   * The snapshot for the current profiles. Resolution memoizes its result, so
   * an unchanged configuration is recognized by identity; a changed one gets a
   * brand-new collection, leaving any snapshot an operation already captured
   * untouched for as long as that operation holds it.
   */
  private current(): PiAiSnapshot {
    const profiles = this.config.profiles()
    if (this.snapshot?.profiles === profiles) return this.snapshot
    const models: MutableModels = createModels(this.config.auth)
    for (const profile of profiles.values()) {
      if (profile.piProvider !== undefined) models.setProvider(profile.piProvider)
    }
    this.snapshot = { profiles, models }
    return this.snapshot
  }

  /** The profile for one route within one snapshot, or the not-owned failure. */
  private profileOf(snapshot: PiAiSnapshot, provider: string): ResolvedPiAiProviderProfile {
    const profile = snapshot.profiles.get(provider)
    if (profile === undefined) {
      throw new LlmError(`pi-ai adapter does not own provider "${provider}"`, 'NO_ADAPTER')
    }
    return profile
  }

  /** The configured descriptor for one exact route/model pair within one snapshot. */
  private modelOf(snapshot: PiAiSnapshot, provider: string, model: string): Model<Api> {
    const profile = this.profileOf(snapshot, provider)
    const failure = profile.modelErrors.get(model)
      ?? (profile.piProvider === undefined ? profile.catalogError : undefined)
    if (failure !== undefined) throw new LlmError(failure, 'INVALID_CONFIG')
    const resolved = snapshot.models.getModel(provider, model)
    if (resolved === undefined) {
      throw new LlmError(`pi-ai provider "${provider}" has no configured model "${model}"`, 'UNKNOWN_MODEL')
    }
    return resolved
  }

  override providerInfo(provider: string): LlmProviderInfo {
    // The configured name, not the route key: `displayName` exists so a
    // deployment can label a route, and a label only the configuration surface
    // reads would leave every selector showing the raw key.
    return { id: provider, name: this.current().profiles.get(provider)?.displayName ?? provider }
  }

  override providerRetryPolicy(provider: string): ResolvedRetryPolicy | undefined {
    return this.current().profiles.get(provider)?.retryPolicy
  }

  override listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    return Promise.resolve().then(async () => {
      const snapshot = this.current()
      const profile = this.profileOf(snapshot, provider)
      try { await this.config.resolveApiKey(provider, profile) }
      catch (error) {
        // A route whose named key does not resolve cannot serve a request, so it offers no models until the key is stored.
        if (error instanceof LlmError && error.code === 'MISSING_CREDENTIAL') return []
        throw error
      }
      return snapshot.models.getModels(provider).map(model => ({
        provider,
        id: model.id,
        name: model.name,
        inputModalities: [...model.input],
      }))
    })
  }

  override resolveModel(
    provider: string,
    model: string,
    _signal?: AbortSignal,
  ): Promise<LlmResolvedModelInfo> {
    return Promise.resolve().then(() => {
      const snapshot = this.current()
      return this.modelInfo(snapshot, provider, model)
    })
  }

  private modelInfo(snapshot: PiAiSnapshot, provider: string, model: string): LlmResolvedModelInfo {
    const profile = this.profileOf(snapshot, provider)
    const resolvedModel = this.modelOf(snapshot, provider, model)
    // A configured level this model cannot take describes as no default, so
    // the request path still refuses it instead of running at `off`.
    const defaultLevel = profile.reasoning === undefined
      ? impliedReasoningLevel(resolvedModel)
      : describableReasoningLevel(resolvedModel, profile.reasoning)
    // Only a cap the deployment configured is a request default; the
    // catalog's `maxTokens` sizes the model and stops there.
    const configuredMaxTokens = profile.configuredMaxTokens.get(model)
    return {
      provider,
      id: model,
      name: resolvedModel.name,
      inputModalities: [...resolvedModel.input],
      context: { contextWindow: resolvedModel.contextWindow },
      ...configuredMaxTokens === undefined ? {} : { defaultMaxTokens: configuredMaxTokens },
      ...reasoningInfo(resolvedModel, defaultLevel),
      ...conversationUpdates(resolvedModel),
    }
  }

  override prepareCall(provider: string, model: string, _signal?: AbortSignal): Promise<PreparedAdapterCall> {
    const snapshot = this.current()
    return Promise.resolve({
      model: this.modelInfo(snapshot, provider, model),
      stream: options => this.observeStream(options, snapshot),
    })
  }

  stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    return this.observeStream(options, this.current())
  }

  /** Observe the terminal usage and outcome of one stream without altering its chunks. */
  private async * observeStream(options: GenerateOptions, snapshot: PiAiSnapshot): AsyncIterable<StreamChunk> {
    const startedAt = new Date().toISOString()
    const started = Date.now()
    let usage: TokenUsage | undefined
    let outcome: string | undefined
    let failureCode: string | undefined
    const keyAttempts: string[] = []
    const failedKeyRefs: string[] = []
    try {
      for await (const chunk of this.streamWithSnapshot(options, snapshot, new Set(), keyAttempts, failedKeyRefs)) {
        if (chunk.type === 'usage') usage = chunk.usage
        if (chunk.type === 'finish') {
          outcome = chunk.reason.kind
          if (chunk.reason.kind === 'error') failureCode = chunk.reason.failure.code
        }
        yield chunk
      }
    } catch (error: unknown) {
      failureCode = error instanceof LlmError ? error.code : 'UNKNOWN'
      throw error
    } finally {
      try {
        this.config.onUsage?.({
          provider: options.provider,
          model: options.model,
          startedAt,
          durationMs: Date.now() - started,
          ...usage === undefined ? {} : { usage },
          ...outcome === undefined ? {} : { outcome },
          ...failureCode === undefined ? {} : { failureCode },
          ...keyAttempts.length === 0 ? {} : { keyAttempts: [...keyAttempts] },
          ...failedKeyRefs.length === 0 ? {} : { failedKeyRefs: [...failedKeyRefs] },
        })
      } catch (observationError: unknown) {
        // Usage accounting is diagnostic only and must not fail the model stream.
        void observationError
      }
    }
  }

  /** Resolve the keys one call may rotate through; a single undefined entry means ambient auth. */
  private async resolveCredentialKeys(
    provider: string,
    profile: ResolvedPiAiProviderProfile,
  ): Promise<readonly (string | undefined)[]> {
    if (this.config.resolveApiKeys !== undefined) {
      const keys = await this.config.resolveApiKeys(provider, profile)
      return keys !== undefined && keys.length > 0 ? keys : [undefined]
    }
    return [await this.config.resolveApiKey(provider, profile)]
  }

  private async * streamWithSnapshot(
    options: GenerateOptions,
    snapshot: PiAiSnapshot,
    visited: ReadonlySet<string> = new Set(),
    keyAttempts: string[] = [],
    failedKeyRefs: string[] = [],
  ): AsyncIterable<StreamChunk> {
    if (options.stop !== undefined) {
      throw new LlmError('llm-pi-ai does not support GenerateOptions.stop', 'UNSUPPORTED_OPTION')
    }
    // One capture per stream call, taken before any await: the profile, the
    // model descriptor, and the collection all come from the same immutable
    // snapshot, and the credential freezes with them. A configuration change
    // mid-request builds a separate snapshot, so this request finishes under
    // the one it started with and the next call picks up the new one.
    const profile = this.profileOf(snapshot, options.provider)
    const model = this.modelOf(snapshot, options.provider, options.model)
    const chain = new Set(visited)
    chain.add(`${options.provider}/${options.model}`)
    const fallbackCandidates = (profile.fallbackModels ?? []).filter(candidate =>
      !chain.has(`${candidate.provider}/${candidate.model}`))
    const hasFallback = fallbackCandidates.length > 0
    const updates = conversationUpdates(model)
    // pi-ai collapses Anthropic tool updates without an initially active declaration.
    const tools = options.tools ?? []
    const needsPlaceholder = model.api === 'anthropic-messages' && updates.toolUpdate === 'in-history'
      && tools.every(tool => tool.deferLoading === true)
      && options.messages.some(message => message.role === 'developer'
        && message.content.some(block => block.type === 'tool-addition' || block.type === 'tool-removal'))
    const request = needsPlaceholder
      ? { ...options, tools: [ANTHROPIC_TOOL_UPDATE_PLACEHOLDER, ...tools] }
      : options
    const reasoning = resolveReasoningLevel(
      model,
      options.reasoningEffort ?? profile.reasoning,
    )
    const keys = await this.resolveCredentialKeys(options.provider, profile)
    const mayRotate = keys.length > 1
    const startIndex = mayRotate
      ? ((this.keyCursors.get(options.provider) ?? 0) % keys.length + keys.length) % keys.length
      : 0
    const streamIdleTimeoutMs = profile.streamIdleTimeoutMs

    try {
      const containsImage = options.messages.some(message => contentHasImage(message.content))
      if (containsImage && !model.input.includes('image')) {
        throw new LlmError(`pi-ai model "${model.id}" does not support image input`, 'UNSUPPORTED_CONTENT')
      }
      const attachments = containsImage ? this.config.resolveAttachments?.() : undefined
      if (containsImage && attachments === undefined) {
        throw new LlmError('pi-ai image input requires the durable attachment service', 'UNSUPPORTED_CONTENT')
      }
      const onReplayDegrade = (reason: string): void => {
        this.config.onReplayDegrade?.({ provider: options.provider, model: options.model, reason })
      }
      const prefixDigests: PrefixDigests = new Map()
      const conversionAbort = new AbortController()
      const conversionSignal = options.signal === undefined
        ? conversionAbort.signal
        : AbortSignal.any([options.signal, conversionAbort.signal])
      let converted: Awaited<ReturnType<typeof toPiContext>>
      try {
        converted = attachments === undefined
          ? toPiContext(request, undefined, onReplayDegrade, updates.systemPromptUpdate === 'in-history', prefixDigests)
          : await toPiContext({ ...request, signal: conversionSignal }, {
            attachments,
            resolveImageAccess: ref => this.config.resolveImageAccess?.(attachments, ref),
            maxRequestImageBytes: profile.maxRequestImageBytes,
            maxRequestImages: profile.maxRequestImages,
            imageOffloadCountQuantum: profile.imageOffloadCountQuantum,
            requestImagePolicy: resolveImageRequestBudget(model, profile),
          }, onReplayDegrade, updates.systemPromptUpdate === 'in-history', prefixDigests)
      } catch (error: unknown) {
        if (options.signal?.aborted) {
          throw new LlmError('pi-ai request aborted by caller', 'ABORTED', { cause: error })
        }
        throw error
      }
      const manualThinking = model.reasoning && reasoning !== undefined && reasoning !== 'off'
        && (model as Model<'anthropic-messages'>).compat?.forceAdaptiveThinking !== true
      const { context, digest } = bindThinkingToPrefix(converted, model.api, prefixDigests, manualThinking, (count) => {
        this.config.onThinkingOmitted?.({ provider: options.provider, model: options.model, count })
      })
      let lastFailure: LlmError | undefined
      for (let offset = 0; offset < keys.length; offset++) {
        const keyIndex = (startIndex + offset) % keys.length
        const apiKey = keys[keyIndex]
        const keyRef = profile.apiKeyRefs[keyIndex] ?? 'ambient'
        keyAttempts.push(keyRef)
        if (mayRotate) this.keyCursors.set(options.provider, keyIndex)
        const consumer = new AbortController()
        const upstream = options.signal === undefined
          ? consumer.signal
          : AbortSignal.any([options.signal, consumer.signal])
        using watchdog = idleWatchdog(upstream, streamIdleTimeoutMs, 'LLM_STREAM_IDLE_TIMEOUT')
        // The last response decides: pi-ai reports each one, and a call it
        // resends ends on the response to the request it sent last.
        let lastResponse: ProviderResponse | undefined
        let committed = false
        let rotated = false
        const pending: StreamChunk[] = []
        let exhausted = false
        try {
          const events = snapshot.models.streamSimple(model, context, {
            ...profileOptions(profile, reasoning, apiKey),
            onResponse: (response) => { lastResponse = response },
            ...options.temperature === undefined ? {} : { temperature: options.temperature },
            ...options.maxTokens === undefined ? {} : { maxTokens: options.maxTokens },
            ...options.sessionId === undefined ? {} : { sessionId: String(options.sessionId) },
            signal: watchdog.signal,
            headers: requestHeaders(profile.headers, options, model.baseUrl, this.config.prepareHeaders),
          })
          const chunks = toStreamChunks(events, model.contextWindow, options.signal, model.id, digest, () => lastResponse)
          const iterator = chunks[Symbol.asyncIterator]()
          try {
            while (true) {
              const result = await watchdog.next(iterator)
              if (result.done) {
                exhausted = true
                break
              }
              const chunk = result.value
              if (committed) {
                if (chunk.type === 'finish' && mayRotate && chunk.reason.kind === 'error'
                  && rotatesCredential(chunk.reason.failure)) {
                  // Output already reached the caller, so the next call rotates instead of replaying this one.
                  this.keyCursors.set(options.provider, (keyIndex + 1) % keys.length)
                  failedKeyRefs.push(keyRef)
                }
                yield chunk
                continue
              }
              pending.push(chunk)
              if (chunk.type === 'finish') {
                if ((mayRotate || hasFallback) && chunk.reason.kind === 'error' && rotatesCredential(chunk.reason.failure)) {
                  // Nothing has reached the caller yet: discard this attempt and try the next key.
                  lastFailure = LlmError.fromFailure(chunk.reason.failure)
                  if (mayRotate) this.keyCursors.set(options.provider, (keyIndex + 1) % keys.length)
                  failedKeyRefs.push(keyRef)
                  rotated = true
                  break
                }
                committed = true
                for (const buffered of pending) yield buffered
                pending.length = 0
              } else if (chunk.type !== 'usage') {
                committed = true
                for (const buffered of pending) yield buffered
                pending.length = 0
              }
            }
          } finally {
            if (!exhausted) {
              consumer.abort('pi-ai stream consumer stopped')
              // A demand the deadline abandoned can stay pending forever, and this
              // generator queues its return behind it; the abort above owns SDK termination.
              /* v8 ignore next -- the detached drain only rejects while unwinding an abandoned stream. */
              void iterator.return(undefined).catch(() => {})
            }
          }
          if (rotated) continue
          if (!committed) {
            for (const buffered of pending) yield buffered
          }
          return
        } catch (error: unknown) {
          if (timeoutOf(watchdog.signal, 'LLM_STREAM_IDLE_TIMEOUT') !== undefined) {
            throw new LlmError(`pi-ai stream idle timeout after ${streamIdleTimeoutMs}ms`, 'TIMEOUT', { cause: error })
          }
          if (options.signal?.aborted) {
            throw new LlmError('pi-ai request aborted by caller', 'ABORTED', { cause: error })
          }
          if ((mayRotate || hasFallback) && error instanceof LlmError && rotatesCredential(error.failure)) {
            if (mayRotate) this.keyCursors.set(options.provider, (keyIndex + 1) % keys.length)
            failedKeyRefs.push(keyRef)
            if (!committed) {
              lastFailure = error
              if (mayRotate) continue
              break
            }
            throw error
          }
          throw error
        } finally {
          consumer.abort('pi-ai stream consumer stopped')
        }
      }
      if (fallbackCandidates.length > 0) {
        let fallbackFailure = lastFailure
        for (const candidate of fallbackCandidates) {
          try {
            yield* this.streamWithSnapshot(
              { ...options, provider: candidate.provider, model: candidate.model },
              snapshot,
              chain,
              keyAttempts,
              failedKeyRefs,
            )
            return
          } catch (fallbackError: unknown) {
            if (fallbackError instanceof LlmError
              && (rotatesCredential(fallbackError.failure)
                || fallbackError.code === 'NO_ADAPTER'
                || fallbackError.code === 'UNKNOWN_MODEL')) {
              fallbackFailure = fallbackError
              continue
            }
            throw fallbackError
          }
        }
        throw fallbackFailure ?? new LlmError('pi-ai stream failed on every configured credential and fallback', 'PI_AI_ERROR')
      }
      throw lastFailure ?? new LlmError('pi-ai stream failed on every configured credential', 'PI_AI_ERROR')
    } catch (error: unknown) {
      if (options.signal?.aborted && !(error instanceof LlmError && error.code === 'ABORTED')) {
        throw new LlmError('pi-ai request aborted by caller', 'ABORTED', { cause: error })
      }
      throw error
    }
  }
}
