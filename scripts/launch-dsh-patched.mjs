#!/usr/bin/env node
/**
 * Launch DeepSeek Harness Desktop after ensuring the local key-pool and
 * 502-rotation patches are current in the installed `app.asar`.
 *
 * Options:
 *   --exe <path>   override the Desktop executable
 *   --check-only   ensure the patch is current without launching the app
 *   --skip-apply   launch without running --apply when the archive is outdated
 */
import { spawn, spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const SCRIPTS_DIR = path.dirname(fileURLToPath(import.meta.url))

function parseArgs(argv) {
  const options = { exe: process.env.DSH_DESKTOP_EXE, checkOnly: false, skipApply: false }
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]
    if (arg === '--check-only') options.checkOnly = true
    else if (arg === '--skip-apply') options.skipApply = true
    else if (arg === '--exe') {
      options.exe = argv[index + 1]
      if (options.exe === undefined) throw new Error('--exe needs a value')
      index += 1
    } else if (arg === '--help' || arg === '-h') {
      console.log('Usage: node scripts/launch-dsh-patched.mjs [--exe <path>] [--check-only] [--skip-apply]')
      process.exit(0)
    } else {
      throw new Error(`unknown argument: ${arg}`)
    }
  }
  return options
}

function defaultExePath() {
  if (process.platform === 'win32') {
    const local = process.env.LOCALAPPDATA ?? path.join(os.homedir(), 'AppData', 'Local')
    return path.join(local, 'Programs', 'DeepSeek Harness', 'DeepSeek Harness.exe')
  }
  if (process.platform === 'darwin') return '/Applications/DeepSeek Harness.app/Contents/MacOS/DeepSeek Harness'
  return path.join(os.homedir(), '.local', 'bin', 'deepseek-harness-desktop')
}

function runPatch(command) {
  const result = spawnSync(process.execPath, [path.join(SCRIPTS_DIR, 'patch-dsh-desktop.mjs'), command], {
    stdio: 'inherit',
    env: process.env,
  })
  if (result.error !== undefined) throw result.error
  return result.status ?? 1
}

try {
  const options = parseArgs(process.argv.slice(2))
  const status = runPatch('--check')
  if (status !== 0) {
    if (options.skipApply) {
      console.error('launch-dsh-patched: installed app.asar is outdated; use --skip-apply only when you accept the old bundles')
    } else {
      console.log('launch-dsh-patched: app.asar is outdated; applying patch...')
      if (runPatch('--apply') !== 0) {
        console.error('launch-dsh-patched: patch apply failed; close DeepSeek Harness completely and retry')
        process.exit(1)
      }
    }
  }
  if (options.checkOnly) process.exit(0)
  const exe = options.exe ?? defaultExePath()
  if (!fs.existsSync(exe)) throw new Error(`DeepSeek Harness executable not found: ${exe}`)
  const child = spawn(exe, [], { detached: true, stdio: 'ignore', env: process.env })
  child.unref()
  console.log(`launch-dsh-patched: launched ${exe}`)
} catch (error) {
  console.error(`launch-dsh-patched: ${error instanceof Error ? error.message : String(error)}`)
  process.exit(1)
}
