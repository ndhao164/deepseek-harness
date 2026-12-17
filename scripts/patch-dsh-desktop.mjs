#!/usr/bin/env node
/**
 * Rebuild and reapply the local DeepSeek Harness Desktop modifications
 * (`llm-pi-ai` multi-key rotation and the Models page key-pool UI) to the
 * installed `app.asar`.
 *
 * Commands:
 *   --check    report whether every patched bundle is present and current
 *   --apply    build the modified packages, back up app.asar, patch and verify
 *   --verify   verify the archive reads and target entries match the repo build
 *   --restore  restore the newest (or --backup <file>) app.asar backup
 *
 * The patch keeps every untouched archive entry at its original offset. When
 * the header length stays the same, only the new file payloads are appended and
 * the header is rewritten in place, which keeps an already-running Desktop
 * process able to read old offsets until it exits. When the header length
 * changes, the archive is rewritten through a temporary file and renamed.
 */
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const TARGETS = [
  {
    name: 'llm-pi-ai',
    asarPath: 'dsh/node_modules/@deepseek-ai/dsh-llm-pi-ai/lib/index.js',
    file: 'packages/llm/llm-pi-ai/lib/index.js',
    markers: ['apiKeyEnvs', 'KEY_ROTATION_CODES'],
  },
  {
    name: 'llm-pi-ai-provider-row',
    asarPath: 'dsh/node_modules/@deepseek-ai/dsh-llm-pi-ai/lib/provider-row.js',
    file: 'packages/llm/llm-pi-ai/lib/provider-row.js',
    markers: ['apiKeyEnvs'],
  },
  {
    name: 'ui-settings-models',
    asarPath: 'dsh/node_modules/@deepseek-ai/dsh-client-ui-settings-models/lib/client.js',
    file: 'packages/client/ui-settings-models/lib/client.js',
    markers: ['keyAddAdditional', 'apiKeyEnvs'],
  },
]
const DSH_PACKAGE_PATH = 'dsh/node_modules/@deepseek-ai/dsh/package.json'
const BACKUP_PREFIX = 'app-'
const HEADER_ALIGN = 4
const INTEGRITY_BLOCK_SIZE = 4 * 1024 * 1024

function parseArgs(argv) {
  const options = {
    command: undefined,
    archive: process.env.DSH_APP_ASAR ?? defaultArchivePath(),
    backupDir: path.join(dshHome(), 'backups', 'dsh-desktop'),
    backup: undefined,
    logFile: path.join(dshHome(), 'logs', 'dsh-patch.log'),
    build: true,
  }
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]
    if (arg === '--check' || arg === '--apply' || arg === '--verify' || arg === '--restore') {
      options.command = arg.slice(2)
    } else if (arg === '--no-build') {
      options.build = false
    } else if (arg === '--archive' || arg === '--backup-dir' || arg === '--backup' || arg === '--log-file') {
      const value = argv[index + 1]
      if (value === undefined || value.startsWith('--')) throw new Error(`${arg} needs a value`)
      index += 1
      if (arg === '--archive') options.archive = value
      else if (arg === '--backup-dir') options.backupDir = value
      else if (arg === '--backup') options.backup = value
      else options.logFile = value
    } else if (arg === '--help' || arg === '-h') {
      options.command = 'help'
    } else {
      throw new Error(`unknown argument: ${arg}`)
    }
  }
  if (options.command === undefined) options.command = 'help'
  return options
}

function dshHome() {
  return process.env.DSH_HOME ?? path.join(os.homedir(), '.dsh')
}

function defaultArchivePath() {
  if (process.platform === 'win32') {
    const local = process.env.LOCALAPPDATA ?? path.join(os.homedir(), 'AppData', 'Local')
    return path.join(local, 'Programs', 'DeepSeek Harness', 'resources', 'app.asar')
  }
  if (process.platform === 'darwin') {
    return '/Applications/DeepSeek Harness.app/Contents/Resources/app.asar'
  }
  return path.join(os.homedir(), '.local', 'share', 'DeepSeek Harness', 'resources', 'app.asar')
}

function align(value) {
  return value + ((HEADER_ALIGN - (value % HEADER_ALIGN)) % HEADER_ALIGN)
}

function readArchiveHeader(archivePath) {
  const fd = fs.openSync(archivePath, 'r')
  try {
    const sizeBuf = Buffer.alloc(8)
    if (fs.readSync(fd, sizeBuf, 0, 8, 0) !== 8) throw new Error('cannot read archive header size')
    const headerPickleSize = sizeBuf.readUInt32LE(4)
    const headerBuf = Buffer.alloc(headerPickleSize)
    if (fs.readSync(fd, headerBuf, 0, headerPickleSize, 8) !== headerPickleSize) {
      throw new Error('cannot read archive header')
    }
    const stringLength = headerBuf.readInt32LE(4)
    const headerString = headerBuf.subarray(8, 8 + stringLength).toString('utf8')
    return {
      headerString,
      header: JSON.parse(headerString),
      headerSize: headerPickleSize,
      dataStart: 8 + headerPickleSize,
    }
  } finally {
    fs.closeSync(fd)
  }
}

function serializeArchiveHeader(header) {
  const json = JSON.stringify(header)
  const jsonBytes = Buffer.from(json, 'utf8')
  const aligned = align(jsonBytes.length)
  const payloadSize = 4 + aligned
  const headerBuf = Buffer.alloc(4 + payloadSize)
  headerBuf.writeUInt32LE(payloadSize, 0)
  headerBuf.writeInt32LE(jsonBytes.length, 4)
  jsonBytes.copy(headerBuf, 8)
  const sizeBuf = Buffer.alloc(8)
  sizeBuf.writeUInt32LE(4, 0)
  sizeBuf.writeUInt32LE(headerBuf.length, 4)
  return Buffer.concat([sizeBuf, headerBuf])
}

function entryOf(header, asarPath) {
  let node = header
  for (const part of asarPath.split('/')) {
    node = node?.files?.[part]
    if (node === undefined) return undefined
  }
  return node
}

function extractEntry(archivePath, headerInfo, asarPath) {
  const entry = entryOf(headerInfo.header, asarPath)
  if (entry === undefined || entry.files !== undefined) return undefined
  if (entry.unpacked === true) {
    return fs.readFileSync(path.join(`${archivePath}.unpacked`, ...asarPath.split('/')))
  }
  const data = Buffer.alloc(entry.size)
  if (data.length === 0) return data
  const fd = fs.openSync(archivePath, 'r')
  try {
    const offset = headerInfo.dataStart + Number(entry.offset)
    if (fs.readSync(fd, data, 0, data.length, offset) !== data.length) {
      throw new Error(`short read for ${asarPath}`)
    }
  } finally {
    fs.closeSync(fd)
  }
  return data
}

function integrityOf(buffer) {
  const hash = createHash('sha256').update(buffer).digest('hex')
  const blocks = []
  for (let offset = 0; offset < buffer.length; offset += INTEGRITY_BLOCK_SIZE) {
    blocks.push(createHash('sha256').update(buffer.subarray(offset, offset + INTEGRITY_BLOCK_SIZE)).digest('hex'))
  }
  if (blocks.length === 0) blocks.push(hash)
  return { algorithm: 'SHA256', hash, blockSize: INTEGRITY_BLOCK_SIZE, blocks }
}

function sha256(buffer) {
  return createHash('sha256').update(buffer).digest('hex')
}

function repoFile(target) {
  return path.join(ROOT, target.file)
}

function readTargetFile(target) {
  const file = repoFile(target)
  if (!fs.existsSync(file)) return undefined
  return fs.readFileSync(file)
}

function checkMarkers(target, data) {
  const text = data.toString('utf8')
  return target.markers.filter(marker => !text.includes(marker))
}

function archiveVersion(archivePath, headerInfo) {
  const entry = entryOf(headerInfo.header, DSH_PACKAGE_PATH)
  if (entry === undefined) return 'unknown'
  try {
    const data = extractEntry(archivePath, headerInfo, DSH_PACKAGE_PATH)
    return data === undefined ? 'unknown' : JSON.parse(data.toString('utf8')).version ?? 'unknown'
  } catch {
    return 'unknown'
  }
}

function logLine(options, message) {
  const line = `${new Date().toISOString()} ${message}`
  try {
    fs.mkdirSync(path.dirname(options.logFile), { recursive: true })
    fs.appendFileSync(options.logFile, `${line}\n`)
  } catch {
    // Logging is best effort; the command output carries the same result.
  }
  console.log(line)
}

function runPnpm(args, cwd) {
  const command = process.platform === 'win32' ? 'pnpm.cmd' : 'pnpm'
  const result = spawnSync(command, args, {
    cwd,
    stdio: 'inherit',
    shell: process.platform === 'win32',
    env: process.env,
  })
  if (result.error !== undefined) throw result.error
  if (result.status !== 0) {
    throw new Error(`pnpm ${args.join(' ')} failed with exit code ${result.status}`)
  }
}

function buildModifiedPackages() {
  console.log('building modified packages...')
  runPnpm(['exec', 'tsc', '-b', 'packages/llm/llm-pi-ai/tsconfig.json', '--pretty', 'false'], ROOT)
  runPnpm(['exec', 'tsdown'], path.join(ROOT, 'packages/llm/llm-pi-ai'))
  const clientTypes = path.join(ROOT, 'packages/client/ui-settings-models/lib/types/index.js')
  if (!fs.existsSync(clientTypes)) {
    runPnpm(['exec', 'tsc', '-b', 'packages/client/ui-settings-models/tsconfig.json', '--pretty', 'false'], ROOT)
  }
  runPnpm(['--filter', '@deepseek-ai/dsh-client-ui-settings-models', 'run', 'bundle'], ROOT)
}

function checkTargets(options, { requireRepoBuild = true } = {}) {
  const headerInfo = readArchiveHeader(options.archive)
  const version = archiveVersion(options.archive, headerInfo)
  const report = []
  let ok = true
  for (const target of TARGETS) {
    const installed = extractEntry(options.archive, headerInfo, target.asarPath)
    const built = readTargetFile(target)
    let status
    if (target.file === undefined) status = 'missing'
    else if (installed === undefined) status = 'missing-entry'
    else if (built === undefined) status = requireRepoBuild ? 'source-missing' : (checkMarkers(target, installed).length === 0 ? 'markers-ok' : 'stale')
    else if (installed.equals(built)) status = 'current'
    else {
      const missing = checkMarkers(target, installed)
      status = missing.length === 0 ? 'stale' : 'missing'
    }
    if (status !== 'current' && status !== 'markers-ok') ok = false
    report.push({ name: target.name, status, installedBytes: installed?.length ?? 0, builtBytes: built?.length ?? 0 })
  }
  console.log(`archive: ${options.archive} (DSH ${version})`)
  for (const item of report) {
    console.log(`  ${item.name.padEnd(26)} ${item.status.padEnd(14)} installed=${item.installedBytes} built=${item.builtBytes}`)
  }
  return { ok, headerInfo, version, report }
}

function backupArchive(options, version) {
  fs.mkdirSync(options.backupDir, { recursive: true })
  const stamp = new Date().toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)
  const backupPath = path.join(options.backupDir, `${BACKUP_PREFIX}${version}-${stamp}.asar`)
  fs.copyFileSync(options.archive, backupPath)
  if (sha256(fs.readFileSync(backupPath)) !== sha256(fs.readFileSync(options.archive))) {
    throw new Error('backup verification failed')
  }
  return backupPath
}

function verifyTargets(archivePath, headerInfo, expected) {
  for (const { target, data } of expected) {
    const actual = extractEntry(archivePath, headerInfo, target.asarPath)
    if (actual === undefined || !actual.equals(data)) {
      throw new Error(`verification failed for ${target.name}`)
    }
  }
}

function applyReplacements(archivePath, replacements, options) {
  const headerInfo = readArchiveHeader(archivePath)
  const version = archiveVersion(archivePath, headerInfo)
  const previousFileCount = countFiles(headerInfo.header)
  const previousUnpacked = countUnpacked(headerInfo.header)
  const changed = []
  let appendedOffset = 0
  const stat = fs.statSync(archivePath)
  const dataLength = stat.size - headerInfo.dataStart
  for (const target of TARGETS) {
    const data = replacements.get(target.name)
    if (data === undefined) continue
    const entry = entryOf(headerInfo.header, target.asarPath)
    if (entry === undefined || entry.files !== undefined) {
      throw new Error(`archive entry not found: ${target.asarPath}`)
    }
    const installed = extractEntry(archivePath, headerInfo, target.asarPath)
    if (installed !== undefined && installed.equals(data)) continue
    entry.size = data.length
    entry.offset = String(dataLength + appendedOffset)
    entry.integrity = integrityOf(data)
    appendedOffset += data.length
    changed.push({ target, data })
  }
  if (changed.length === 0) {
    console.log('archive already has every patched bundle; nothing to change')
    return 0
  }
  const backupPath = backupArchive(options, version)
  console.log(`backup: ${backupPath}`)
  const prefix = serializeArchiveHeader(headerInfo.header)
  const newHeaderSize = prefix.length - 8
  const expected = changed.map(({ target, data }) => ({ target, data }))
  const oldSize = stat.size
  if (prefix.length === headerInfo.dataStart) {
    // Keep the data start fixed; append new payloads and rewrite the same-length header last.
    const fd = fs.openSync(archivePath, 'r+')
    try {
      let cursor = oldSize
      for (const { data } of changed) {
        const written = fs.writeSync(fd, data, 0, data.length, cursor)
        if (written !== data.length) throw new Error('short append while patching')
        cursor += data.length
      }
      const writtenPrefix = fs.writeSync(fd, prefix, 0, prefix.length, 0)
      if (writtenPrefix !== prefix.length) throw new Error('short header write while patching')
    } finally {
      fs.closeSync(fd)
    }
  } else {
    const tempPath = `${archivePath}.patch-tmp`
    const out = fs.openSync(tempPath, 'w')
    const input = fs.openSync(archivePath, 'r')
    try {
      fs.writeSync(out, prefix, 0, prefix.length, 0)
      let position = headerInfo.dataStart
      let outputPosition = prefix.length
      const chunk = Buffer.allocUnsafe(8 * 1024 * 1024)
      while (position < oldSize) {
        const read = fs.readSync(input, chunk, 0, Math.min(chunk.length, oldSize - position), position)
        if (read <= 0) throw new Error('source archive ended early')
        fs.writeSync(out, chunk, 0, read, outputPosition)
        position += read
        outputPosition += read
      }
      for (const { data } of changed) {
        fs.writeSync(out, data, 0, data.length, outputPosition)
        outputPosition += data.length
      }
    } finally {
      fs.closeSync(input)
      fs.closeSync(out)
    }
    try {
      fs.renameSync(tempPath, archivePath)
    } catch (error) {
      try { fs.unlinkSync(tempPath) } catch { /* temp cleanup is best effort */ }
      throw new Error(`cannot replace ${archivePath} (${error.code ?? error.message}); close DeepSeek Harness completely and run --apply again`)
    }
    console.log(`rewrote archive (header grew from ${headerInfo.headerSize} to ${newHeaderSize} bytes)`)
  }
  const patched = readArchiveHeader(archivePath)
  verifyTargets(archivePath, patched, expected)
  if (countFiles(patched.header) !== previousFileCount || countUnpacked(patched.header) !== previousUnpacked) {
    throw new Error('archive entry inventory changed while patching')
  }
  for (const { target, data } of expected) {
    const missing = checkMarkers(target, data)
    if (missing.length > 0) throw new Error(`built ${target.name} is missing markers: ${missing.join(', ')}`)
  }
  return changed.length
}

function countFiles(header) {
  let count = 0
  const walk = (node) => {
    if (node?.files === undefined) return
    for (const child of Object.values(node.files)) {
      if (child.files !== undefined) walk(child)
      else count += 1
    }
  }
  walk(header)
  return count
}

function countUnpacked(header) {
  let count = 0
  const walk = (node) => {
    if (node?.files === undefined) return
    for (const child of Object.values(node.files)) {
      if (child.files !== undefined) walk(child)
      else if (child.unpacked === true) count += 1
    }
  }
  walk(header)
  return count
}

function commandCheck(options) {
  const result = checkTargets(options, { requireRepoBuild: true })
  logLine(options, `check: ${result.ok ? 'patched' : 'outdated'} (DSH ${result.version})`)
  if (!result.ok) process.exitCode = 1
}

function commandVerify(options) {
  const headerInfo = readArchiveHeader(options.archive)
  const version = archiveVersion(options.archive, headerInfo)
  const verified = []
  for (const target of TARGETS) {
    const installed = extractEntry(options.archive, headerInfo, target.asarPath)
    if (installed === undefined) throw new Error(`missing archive entry: ${target.asarPath}`)
    const missing = checkMarkers(target, installed)
    if (missing.length > 0) throw new Error(`${target.name} is missing markers: ${missing.join(', ')}`)
    const built = readTargetFile(target)
    if (built !== undefined && !installed.equals(built)) {
      throw new Error(`${target.name} differs from the repo build (${installed.length} vs ${built.length} bytes)`)
    }
    verified.push(`${target.name}=${installed.length}B`)
  }
  logLine(options, `verify: ok (DSH ${version}) ${verified.join(' ')}`)
}

function commandApply(options) {
  if (options.build) buildModifiedPackages()
  const replacements = new Map()
  for (const target of TARGETS) {
    const data = readTargetFile(target)
    if (data === undefined) throw new Error(`missing built bundle: ${target.file} (run without --no-build)`)
    const missing = checkMarkers(target, data)
    if (missing.length > 0) throw new Error(`built ${target.name} is missing markers: ${missing.join(', ')}`)
    replacements.set(target.name, data)
  }
  const changed = applyReplacements(options.archive, replacements, options)
  const result = checkTargets(options, { requireRepoBuild: false })
  if (!result.ok) throw new Error('post-patch check failed')
  logLine(options, `apply: patched ${changed} bundle(s) (DSH ${result.version})`)
}

function newestBackup(options) {
  if (options.backup !== undefined) return options.backup
  if (!fs.existsSync(options.backupDir)) throw new Error(`no backup directory: ${options.backupDir}`)
  const backups = fs.readdirSync(options.backupDir)
    .filter(name => name.startsWith(BACKUP_PREFIX) && name.endsWith('.asar'))
    .map(name => path.join(options.backupDir, name))
    .sort((left, right) => fs.statSync(right).mtimeMs - fs.statSync(left).mtimeMs)
  if (backups.length === 0) throw new Error(`no backup found in ${options.backupDir}`)
  return backups[0]
}

function commandRestore(options) {
  const backup = newestBackup(options)
  const tempPath = `${options.archive}.restore-tmp`
  fs.copyFileSync(backup, tempPath)
  try {
    fs.renameSync(tempPath, options.archive)
  } catch (error) {
    try { fs.unlinkSync(tempPath) } catch { /* temp cleanup is best effort */ }
    throw new Error(`cannot replace ${options.archive} (${error.code ?? error.message}); close DeepSeek Harness completely and run --restore again`)
  }
  readArchiveHeader(options.archive)
  logLine(options, `restore: restored ${path.basename(backup)} to ${options.archive}`)
}

function printHelp() {
  console.log(`Usage: node scripts/patch-dsh-desktop.mjs <command> [options]

Commands:
  --check      check installed app.asar against the repo build
  --apply      build modified packages and patch the installed app.asar
  --verify     validate archive readability and patched bundle markers
  --restore    restore the newest app.asar backup (or --backup <file>)

Options:
  --archive <path>     app.asar path (default: installed DeepSeek Harness app.asar)
  --backup-dir <dir>   backup directory (default: \$DSH_HOME/backups/dsh-desktop)
  --backup <file>      explicit backup file for --restore
  --log-file <file>    patch log path (default: \$DSH_HOME/logs/dsh-patch.log)
  --no-build           skip rebuilding packages (useful for tests)`)
}

try {
  const options = parseArgs(process.argv.slice(2))
  if (!fs.existsSync(options.archive)) throw new Error(`app.asar not found: ${options.archive}`)
  if (options.command === 'check') commandCheck(options)
  else if (options.command === 'apply') commandApply(options)
  else if (options.command === 'verify') commandVerify(options)
  else if (options.command === 'restore') commandRestore(options)
  else printHelp()
} catch (error) {
  console.error(`patch-dsh-desktop: ${error instanceof Error ? error.message : String(error)}`)
  process.exitCode = 1
}
