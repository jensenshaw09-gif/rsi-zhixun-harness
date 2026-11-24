// Cordis native plugin. The host binds the context; Python remains effect owner.
export const name = 'industrial-harness'
export const inject = ['tools']
const roster = ['round_summary', 'diagnostics', 'propose_action', 'operation_result']
const full = roster.map(n => `mcp__industrial__${n}`)
export function apply(ctx, config) {
  if (!config || config.contract !== 'dsh-control-v1' ||
      typeof config.contextHash !== 'string' || !/^[a-f0-9]{64}$/.test(config.contextHash)) {
    throw new Error('industrial bound context contract/hash required')
  }
  process.stderr.write(JSON.stringify({type:'industrial-plugin-ready', context_sha256:config.contextHash}) + '\n')
  ctx.tools.guard(exec => {
    const names = ctx.tools.definitions().map(x => x.name)
    if (full.some(n => names.filter(x => x === n).length !== 1) ||
        names.some(n => !full.includes(n))) return 'industrial tool roster mismatch'
    if (!full.includes(exec.name)) return 'outside industrial roster'
  })
  ctx.on('tools/result', (exec, result) => {
    // Observational only: failures must never alter a committed tool result.
    try {
      process.stderr.write(JSON.stringify({type:'industrial-tool-result', context_sha256:config.contextHash,
        name:exec.name, call_id:String(exec.callId), is_error:!!result.isError}) + '\n')
    } catch (_) {}
  })
}
