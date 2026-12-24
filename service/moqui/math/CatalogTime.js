/*
 * Shared timestamp parsing helper for Catalog.js and Composition.js.
 * Preserves full millisecond precision and respects explicit UTC ('Z') and +/-HH:MM offsets.
 */
function millis(ts) {
    if (ts == null) return null
    if (typeof ts === "number") return ts
    if (typeof ts === "string") {
        const s = ts.trim()
        if (!s) return null
        if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s)
        const iso = s.includes("T") ? s : s.replace(" ", "T")
        const parsed = Date.parse(iso.endsWith("Z") || /[+-]\d\d:\d\d$/.test(iso) ? iso : iso + "Z")
        if (Number.isFinite(parsed)) return parsed
    }
    return Number(ec.user.timestampMillis(ts))
}

;({ millis })
