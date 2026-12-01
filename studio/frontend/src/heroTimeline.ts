// All values are derived from position in the pin. Reverse scrolling samples the same curve.
function easeBetween(progress: number, start: number, end: number) {
  const fraction = Math.min(1, Math.max(0, (progress - start) / (end - start)))
  return fraction * fraction * (3 - 2 * fraction)
}

export function sampleHero(progress: number) {
  const approach = easeBetween(progress, .16, .65)
  const immerse = easeBetween(progress, .43, .84)
  const disperse = easeBetween(progress, .73, 1)
  return {
    scale: 1 + .69 * approach + .46 * immerse,
    push: .94 * approach + .53 * immerse,
    disperse,
    opacity: 1 - easeBetween(progress, .76, 1),
  }
}
