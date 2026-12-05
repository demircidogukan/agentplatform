import { api } from '../api.js'

// A project as a JSON file: download one, or create a project from one.

export async function exportProject(id, setToast) {
  try {
    const p = await api.project(id)
    const url = URL.createObjectURL(new Blob([JSON.stringify(p, null, 2)], { type: 'application/json' }))
    const a = document.createElement('a')
    a.href = url
    a.download = `${id}.json`
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  } catch (e) { setToast(`Export failed: ${e.message}`) }
}

export async function importProject(file, { reloadProjects, setToast }) {
  try {
    let data
    try { data = JSON.parse((await file.text()).replace(/^﻿/, '')) } catch { throw new Error('The file is not valid JSON.') }
    if (!data?.flow) throw new Error('Not a project file (no "flow").')
    const name = window.prompt('Name for the imported project:', data.name || file.name.replace(/\.json$/, ''))?.trim()
    if (!name) return
    const p = await api.createProject(name, data.interactive !== false)
    await api.saveProject(p.id, { ...data, id: p.id, name })
    await reloadProjects()
    setToast(`Imported “${name}”.`)
  } catch (err) { alert(`Import failed: ${err.message}`) }
}
