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

/*
 * BM17: a writer in JavaScript, for this test only (no math of moqui-math is in JavaScript): the rows of a buffer as
 * text of 0 and 1 to its payload and its manifest, by the contract alone. It is the second writer the kernel's bytes
 * are compared with, both ways: what it writes is read by the compiler and the engines, what a run writes is read here.
 */
function write(shape, rows, members) {
    const last = shape[shape.length - 1]
    const stride = Math.ceil(last / 8)
    const payload = new Uint8Array(rows.length * stride)
    rows.forEach((row, r) => {
        for (let j = 0; j < last; j++) if (row[j] === "1") payload[r * stride + (j >> 3)] |= 1 << (j & 7)
    })
    const axes = shape.map((size, k) => members && members[k]
        ? { size, memberDigest: "sha256:" + ec.resource.digestText(members[k].join("\n")) }
        : { size })
    return {
        payload,
        manifest: { version: 1, shape, layout: "row-major", bitOrder: "lsb0", rowStrideBytes: stride, encoding: "packed", axes,
            payloadChecksum: sha256(payload) }
    }
}

// the rows of a predicate over a shape [n, m], as text
const rowsOf = (n, m, f) => Array.from({ length: n }, (_, i) => Array.from({ length: m }, (_, j) => f(i, j) ? "1" : "0").join(""))
// a JSON value with the keys of its objects in order
const canonical = v => JSON.stringify(v, (k, x) => x && typeof x === "object" && !Array.isArray(x)
    ? Object.keys(x).sort().reduce((o, key) => (o[key] = x[key], o), {}) : x)
const ones = row => row.split("").filter(c => c === "1").length

feature("the writer in JavaScript gives the bytes and the manifest of every fixture", {
    when() {
        const manifest = JSON.parse(text("manifest.json"))
        const expected = JSON.parse(text("expected.json"))
        const wrong = []
        for (const [name, m] of Object.entries(manifest.buffers)) {
            const e = expected.buffers[name]
            const rows = e.shape.length === 1 ? (e.rows.length ? e.rows : [""]) : e.rows
            const w = write(e.shape, e.shape.length === 1 ? [rows.join("")] : rows, e.members)
            if (hex(w.payload) !== e.hex) wrong.push(name + ": payload " + hex(w.payload))
            const fixture = Object.assign({}, m)
            delete fixture.file
            if (JSON.stringify(w.manifest) !== JSON.stringify(fixture)) wrong.push(name + ": manifest " + JSON.stringify(w.manifest))
        }
        return { wrong }
    },
    then({ wrong }) {
        wrong.length == 0
    }
})

const BITS = "test-bits/"
const DATA = "file:" + ec.factory.getRuntimePath() + "/math/data/" + BITS

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

feature("a buffer written in JavaScript is read by the compiler and the engines, with the members of its sets", {
    when() {
        login("john.doe")
        const M = rowsOf(5, 139, (i, j) => (i * 7 + j * 3) % 5 === 0)
        const J = ["p", "q", "r"]
        const files = {
            "m.bits": write([5, 139], M),
            "v.bits": write([3], ["101"], [J]),
            // the same bits over the members in another order: another set for the reader
            "w.bits": write([3], ["101"], [["q", "p", "r"]])
        }
        const listed = {}
        for (const [name, w] of Object.entries(files)) {
            const side = JSON.stringify(w.manifest)
            ec.resource.getLocationReference(DATA + name).putBytes(w.payload)
            ec.resource.getLocationReference(DATA + name + ".json").putText(side)
            listed[name] = ec.resource.digestBytes(w.payload)
            listed[name + ".json"] = ec.resource.digestText(side)
        }
        ec.resource.getLocationReference(DATA + "manifest.json").putText(JSON.stringify(listed))
        const model = file => [
            "definition ReadBits : LinearAlgebra",
            "  let J = {p, q, r}",
            "  let M ∈ 𝔹^{5×139}",
            "  let v ∈ 𝔹^J",
            "  rows ≔ sum(𝟙(M); dim = 2)",
            "  n ≔ sum(𝟙(M))",
            "  k ≔ sum(𝟙(v))",
            "model read_bits ≔ ReadBits solved by Reference",
            "  where in \"" + BITS + "\" verified by \"manifest.json\":",
            "    M ← \"m.bits\",  v ← \"" + file + "\"",
            ""
        ].join("\n")
        const run = call("moqui.math.MathServices.run#MathModel", { text: model("v.bits"), outputs: ["rows", "n", "k"] })
        const reordered = failure(() => call("moqui.math.MathServices.run#MathModel", { text: model("w.bits"), outputs: ["k"] }))
        return { run, reordered, expectedRows: M.map(ones) }
    },
    then({ run, reordered, expectedRows }) {
        JSON.stringify(run.results.rows) == JSON.stringify(expectedRows)
        run.results.n == expectedRows.reduce((a, b) => a + b, 0)
        run.results.k == 2
        String(reordered).includes("E020") && String(reordered).includes("BB006")
    }
})

feature("a boolean result a run writes is read here, and the writer in JavaScript gives the same bytes", {
    when() {
        login("john.doe")
        const I = ["a", "b", "c"], J = Array.from({ length: 70 }, (_, j) => "m" + j)
        const values = Array.from({ length: 3 }, (_, i) => Array.from({ length: 70 }, (_, j) => ((i * 11 + j * 5) % 7) - 3))
        const text = [
            "definition Signs : LinearAlgebra",
            "  let I = {" + I.join(", ") + "}",
            "  let J = {" + J.join(", ") + "}",
            "  let X ∈ ℝ^{I×J}",
            "  B ≔ X > 0",
            "model signs ≔ Signs solved by Reference",
            ""
        ].join("\n")
        const run = withConf("moqui-math@inline-result-bytes", "8", () =>
            call("moqui.math.MathServices.run#MathModel", { text, persist: true, replace: true, inputs: { X: values }, outputs: ["B"] }))
        const at = name => "runtime://math/runs/" + name
        const stream = ec.resource.getLocationReference(at(run.results.B.location)).openStream()
        let payload
        try {
            payload = new Uint8Array(stream.readAllBytes())
        } finally {
            stream.close()
        }
        const manifest = JSON.parse(ec.resource.getLocationReference(at(run.results.B.manifest)).getText())
        const expected = rowsOf(3, 70, (i, j) => values[i][j] > 0)
        const mine = write([3, 70], expected, [I, J])
        return { run, got: read(manifest, payload, Infinity, [I, J]), expected, manifest, payload: hex(payload), mine: { manifest: mine.manifest, payload: hex(mine.payload) } }
    },
    then({ run, got, expected, manifest, payload, mine }) {
        run.results.B.location.endsWith(".bits")
        JSON.stringify(got.rows) == JSON.stringify(expected)
        payload == mine.payload
        // the same fields and values: JSON does not order the keys of an object
        canonical(manifest) == canonical(mine.manifest)
        manifest.payloadChecksum == "sha256:" + run.results.B.sha256
    }
})

/*
 * The two planes of Language.md 8.19 as a consumer calls them (docs/RelationsForConsumers.md): the model stored once,
 * run by its id; the classification given as arrays, or as buffers of the contract under the data root. The
 * consumer's JavaScript orchestrates and reads the pairs of the results; it computes no product, it packs no bit.
 */
const TWO_PLANES = "component://moqui-math/test/fixtures/two-planes/"
const TWO_DATA = "file:" + ec.factory.getRuntimePath() + "/math/data/test-two-planes/"
const PLANES = [
    "definition TwoPlanes : LinearAlgebra",
    "  let P, K, R be sets",
    "  let H ∈ 𝔹^{P×K}",
    "  let Y, N ∈ 𝔹^{K×R}",
    "  C ≔ H · Y",
    "  E ≔ H · N",
    "  both ≔ C ∧ E",
    "  open ≔ ¬C ∧ ¬E",
    "model two_planes ≔ TwoPlanes solved by Direct",
    "",
    "model two_planes_from_buffers ≔ TwoPlanes solved by Direct",
    "  where in \"test-two-planes/\" verified by \"manifest.json\":",
    "    H ← \"H.bits\",  Y ← \"Y.bits\",  N ← \"N.bits\"",
    ""
].join("\n")

feature("the two planes are run by a consumer from its JavaScript, with arrays or with buffers, and give the pairs of the example", {
    when() {
        login("john.doe")
        const expected = JSON.parse(ec.resource.getLocationReference(TWO_PLANES + "expected.json").getText())
        for (const f of ["H.bits", "H.bits.json", "Y.bits", "Y.bits.json", "N.bits", "N.bits.json", "manifest.json"]) {
            const stream = ec.resource.getLocationReference(TWO_PLANES + f).openStream()
            try {
                ec.resource.getLocationReference(TWO_DATA + f).putStream(stream)
            } finally {
                stream.close()
            }
        }
        call("moqui.math.MathServices.load#Math", { text: PLANES, persist: true, replace: true })
        const { P, K, R } = expected.sets
        const relation = (rows, cols, pairs) => rows.map(a => cols.map(c => pairs.some(([x, y]) => x === a && y === c) ? 1 : 0))
        const H = relation(P, K, [["plc", "safety"], ["plc", "ethernet"], ["contactor", "safety"], ["contactor", "power"], ["supply", "power"],
            ["plc-2", "safety"], ["plc-2", "ethernet"]])
        const Y = relation(K, R, [["safety", "r1"], ["safety", "r2"], ["ethernet", "r2"], ["ethernet", "r3"], ["power", "r4"]])
        const N = relation(K, R, [["power", "r1"], ["ethernet", "r4"]])
        const outputs = ["C", "E", "both", "open"]
        const arrays = call("moqui.math.MathServices.run#MathModel", { mathModelId: "two_planes", inputs: { P, K, R, H, Y, N }, outputs })
        const buffers = call("moqui.math.MathServices.run#MathModel", { mathModelId: "two_planes_from_buffers", inputs: { P, K, R }, outputs })
        // the members in another order than the buffers': another revision of the set, refused
        const reordered = failure(() => call("moqui.math.MathServices.run#MathModel",
            { mathModelId: "two_planes_from_buffers", inputs: { P: [P[1], P[0], P[2], P[3]], K, R }, outputs }))
        const pairsOf = m => m.flatMap((row, i) => row.flatMap((b, j) => b ? [P[i] + " → " + R[j]] : []))
        const read = run => Object.fromEntries(outputs.map(o => [o, pairsOf(run.results[o])]))
        return { expected, arrays: read(arrays), buffers: read(buffers), engine: arrays.engine, reordered }
    },
    then({ expected, arrays, buffers, engine, reordered }) {
        ["C", "E", "both", "open"].every(o => JSON.stringify(arrays[o]) == JSON.stringify(expected[o]))
        ["C", "E", "both", "open"].every(o => JSON.stringify(buffers[o]) == JSON.stringify(expected[o]))
        engine == "MmsmFaer"
        String(reordered).includes("E020") && String(reordered).includes("BB006")
    }
})
