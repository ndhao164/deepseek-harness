#!/usr/bin/env node
/**
 * Build a local DeepSeek Harness Desktop package from this fork.
 *
 * This is the durable alternative to patching an installed app.asar: the
 * packaged app contains the modified `llm-pi-ai` provider and Models UI
 * directly. Windows signing and release publishing follow
 * `apps/desktop/windows-signing/README.md`.
 *
 * Usage:
 *   node scripts/package-dsh-desktop-fork.mjs [--skip-build] [--dir]
 *     [--target <root package script>]
 *
 * Defaults target `package:desktop:win:x64:unsigned` on Windows, and the
 * corresponding unsigned or directory script on macOS/Linux.
 */
import { spawnSync } from 'node:child_process'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

function parseArgs(argv) {
  const options = { skipBuild: false, target: undefined }
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]
    if (arg === '--skip-build') options.skipBuild = true
    else if (arg === '--dir') {
      const platform = process.platform === 'win32' ? 'win:x64' : process.platform === 'darwin' ? 'mac:x64' : 'linux:x64'
      options.target = `package:desktop:${platform}:dir`
    } else if (arg === '--target') {
      options.target = argv[index + 1]
      if (options.target === undefined) throw new Error('--target needs a value')
      index += 1
    } else if (arg === '--help' || arg === '-h') {
      console.log('Usage: node scripts/package-dsh-desktop-fork.mjs [--skip-build] [--dir] [--target <package script>]')
      process.exit(0)
    } else {
      throw new Error(`unknown argument: ${arg}`)
    }
  }
  if (options.target === undefined) {
    options.target = process.platform === 'win32'
      ? 'package:desktop:win:x64:unsigned'
      : process.platform === 'darwin'
        ? 'package:desktop:mac:x64:unsigned'
        : 'package:desktop:linux:x64:local'
  }
  return options
}

function runPnpm(args) {
  const command = process.platform === 'win32' ? 'pnpm.cmd' : 'pnpm'
  const result = spawnSync(command, args, {
    cwd: ROOT,
    stdio: 'inherit',
    shell: process.platform === 'win32',
    env: process.env,
  })
  if (result.error !== undefined) throw result.error
  if (result.status !== 0) throw new Error(`pnpm ${args.join(' ')} failed with exit code ${result.status}`)
}

try {
  const options = parseArgs(process.argv.slice(2))
  if (!options.skipBuild) runPnpm(['run', 'build'])
  runPnpm(['run', options.target])
  console.log(`package-dsh-desktop-fork: finished ${options.target}`)
} catch (error) {
  console.error(`package-dsh-desktop-fork: ${error instanceof Error ? error.message : String(error)}`)
  process.exit(1)
}
