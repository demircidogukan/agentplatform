import { useCallback, useEffect, useRef, useState } from 'react'

const LIMIT = 100     // steps kept
const MERGE_MS = 800  // edits closer together than this are one step: a drag, a burst of typing

// Undo / redo for the open project's flow: boxes, connections, their settings and the agents'
// own canvases. Every real edit goes through `markDirty(true)` (it stands in for setDirty), so
// that is where the flow as it was just before gets recorded. Selection, panels and test turns
// aren't edits and aren't recorded. Opening another project starts a fresh history.
export function useHistory(project, setProject, setDirty) {
  const past = useRef([])
  const future = useRef([])
  const lastEdit = useRef(0)
  const current = useRef(project)
  current.current = project
  const [, rerender] = useState(0)
  const changed = () => rerender((n) => n + 1)

  useEffect(() => {
    past.current = []; future.current = []; lastEdit.current = 0; changed()
  }, [project?.id])

  const markDirty = useCallback((value) => {
    if (value === true && current.current) {
      const now = Date.now()
      if (now - lastEdit.current > MERGE_MS) {
        past.current = [...past.current.slice(-(LIMIT - 1)), current.current.flow]
        future.current = []
        changed()
      }
      lastEdit.current = now
    }
    setDirty(value)
  }, [setDirty])

  // Moves one flow from `from` to the open project, the open one onto `to`; returns the flow now open.
  const step = useCallback((from, to) => {
    const p = current.current
    if (!p || !from.current.length) return null
    const flow = from.current[from.current.length - 1]
    from.current = from.current.slice(0, -1)
    to.current = [...to.current, p.flow]
    lastEdit.current = 0
    setProject((x) => ({ ...x, flow }))
    setDirty(true)
    changed()
    return flow
  }, [setProject, setDirty])

  const undo = useCallback(() => step(past, future), [step])
  const redo = useCallback(() => step(future, past), [step])
  return { markDirty, undo, redo, canUndo: past.current.length > 0, canRedo: future.current.length > 0 }
}
