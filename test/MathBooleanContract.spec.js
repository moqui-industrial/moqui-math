/*
 * The fixtures of the boolean buffer contract (docs/BooleanBufferContract.md, BM5), read in the server's JavaScript with
 * its own decoder: each buffer has the bits of expected.json, each invalid case is refused with its code. The Rust check
 * (crates/math-engines/tests/boolean_contract.rs) has another decoder.
 */
spec({})

const DIR = "component://moqui-math/test/fixtures/boolean/"
const text = name => ec.resource.getLocationReference(DIR + name).getText()
const bytesOf = name => {
    const stream = ec.resource.getLocationReference(DIR + name).openStream()
    try {
        return new Uint8Array(stream.readAllBytes())
    } finally {
        stream.close()
    }
}
const sha256 = bytes => "sha256:" + ec.resource.digestBytes(bytes)
const LIMIT = 2 ** 53

// the rows of a buffer as text, or {code} of its first failing check (contract, section 3)
function read(m, payload, maxBytes, members) {
    if (m.version !== 1) return { code: "BB001" }
    if (m.layout !== "row-major" || m.bitOrder !== "lsb0" || m.encoding !== "packed") return { code: "BB007" }
    const shape = m.shape
    if (!Array.isArray(shape) || shape.length === 0 || shape.some(d => !Number.isInteger(d) || d < 0 || d >= LIMIT)) return { code: "BB002" }
    const last = shape[shape.length - 1]
    const stride = Math.ceil(last / 8)
    const rows = shape.slice(0, -1).reduce((a, b) => a * b, 1)
    if (rows * stride >= LIMIT || m.rowStrideBytes !== stride) return { code: "BB002" }
    if (rows * stride > maxBytes) return { code: "BB008" }
    if (payload.length !== rows * stride) return { code: "BB003" }
    if (m.payloadChecksum !== sha256(payload)) return { code: "BB005" }
    for (let r = 0; r < rows; r++)
        for (let j = last; j < stride * 8; j++) if ((payload[r * stride + (j >> 3)] >> (j & 7)) & 1) return { code: "BB004" }
    if (m.axes !== undefined && (!Array.isArray(m.axes) || m.axes.length !== shape.length || m.axes.some((a, k) => a.size !== shape[k]))) return { code: "BB006" }
    if (members)
        for (let k = 0; k < m.axes.length; k++) {
            const d = m.axes[k].memberDigest
            if (d !== "sha256:" + ec.resource.digestText(members[k].join("\n"))) return { code: "BB006" }
        }
    const out = []
    for (let r = 0; r < rows; r++) {
        let row = ""
        for (let j = 0; j < last; j++) row += (payload[r * stride + (j >> 3)] >> (j & 7)) & 1 ? "1" : "0"
        out.push(row)
    }
    return { rows: out }
}

const hex = bytes => Array.from(bytes, b => b.toString(16).padStart(2, "0")).join(" ")

feature("every fixture has the bits and the checksum of expected.json", {
    when() {
        const manifest = JSON.parse(text("manifest.json"))
        const expected = JSON.parse(text("expected.json"))
        const wrong = []
        for (const [name, m] of Object.entries(manifest.buffers)) {
            const e = expected.buffers[name]
            const payload = bytesOf(m.file)
            if (hex(payload) !== e.hex) wrong.push(name + ": payload " + hex(payload))
            const got = read(m, payload, Infinity, e.members)
            if (got.code) wrong.push(name + ": " + got.code)
            else if (JSON.stringify(got.rows) !== JSON.stringify(e.rows)) wrong.push(name + ": rows")
        }
        return { wrong, count: Object.keys(manifest.buffers).length, v8: hex(bytesOf("vector-8.bin")), m35: hex(bytesOf("matrix-3x5.bin")) }
    },
    then({ wrong, count, v8, m35 }) {
        wrong.length == 0
        count == 8
        v8 == "4d"
        m35 == "15 06 1f"
    }
})

feature("every invalid case is refused with its code", {
    when() {
        const manifest = JSON.parse(text("manifest.json"))
        const expected = JSON.parse(text("expected.json"))
        const wrong = []
        for (const c of expected.invalid) {
            const m = Object.assign({}, manifest.buffers[c.from], c.change || {})
            let payload = bytesOf(manifest.buffers[c.from].file)
            const base = expected.buffers[c.from].members
            const members = base ? base.map(a => a.slice()) : null
            if (c.truncate) payload = payload.slice(0, payload.length - c.truncate)
            if (c.append) {
                const longer = new Uint8Array(payload.length + 1)
                longer.set(payload)
                longer[payload.length] = parseInt(c.append, 16)
                payload = longer
            }
            if (c.orByte) payload[c.orByte.at] |= parseInt(c.orByte.mask, 16)
            if (c.rechecksum) m.payloadChecksum = sha256(payload)
            if (c.members) {
                const a = members[c.members.axis], [i, j] = c.members.swap
                ;[a[i], a[j]] = [a[j], a[i]]
            }
            const got = read(m, payload, c.readerMaxBytes ?? Infinity, members)
            if (got.code !== c.code) wrong.push(c.case + ": " + (got.code || "read"))
        }
        return { wrong, count: expected.invalid.length }
    },
    then({ wrong, count }) {
        wrong.length == 0
        count == 13
    }
})
