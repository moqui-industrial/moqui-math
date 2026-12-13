// node --test editor/test: the table of the characters and the extension's replacement (Language.md 2.4). That no
// character is one the lexer refuses is tested by the lexer itself (crates/math-lang/src/lexer.rs).
"use strict"
const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const path = require("node:path")

const root = path.join(__dirname, "../..")
const read = (...p) => fs.readFileSync(path.join(root, ...p), "utf8")
const text = read("editor/latex-symbols.json")
const symbols = JSON.parse(text)
const { replacement, begun } = require("../vscode/symbols")

test("no command is written twice, and each is one character", () => {
    const commands = [...text.matchAll(/^\s*"((?:[^"\\]|\\.)+)":/gm)].map(m => JSON.parse(`"${m[1]}"`))
    assert.equal(commands.length, Object.keys(symbols).length)
    for (const [command, symbol] of Object.entries(symbols)) {
        assert.match(command, /^\\([A-Za-z]+|[\^_].)$/)
        assert.equal([...symbol].length, 1, command)
    }
})

test("every character of the corpus and of the examples of Language.md has a command", () => {
    const known = new Set(Object.values(symbols))
    // a precomposed letter is written as its letter and its mark: ẋ is x\dot
    const missing = code => [...code.normalize("NFD")].filter(c => c.codePointAt(0) > 127 && !known.has(c))
    // comments and quoted names are prose
    const code = source => source.replace(/"(?:[^"\\\n]|\\.)*"/g, "").replace(/%.*$/gm, "")
    for (const f of fs.readdirSync(path.join(root, "test/math")).filter(f => f.endsWith(".math"))) {
        assert.deepEqual(missing(code(read("test/math", f))), [], f)
    }
    // the examples in blocks, without what stands for something left out
    for (const [, block] of read("docs/Language.md").matchAll(/```\n(definition [^]*?)```/g)) {
        assert.deepEqual(missing(code(block).replace(/…/g, "")), [], block.slice(0, 60))
    }
})

const typed = line => {
    const r = replacement(line, symbols)
    return r && line.slice(0, line.length - r.length) + r.text
}

test("a command before the cursor becomes its character", () => {
    assert.equal(typed("\\forall"), "∀")
    assert.equal(typed("∀ i \\in"), "∀ i ∈")
    assert.equal(typed("x\\^2"), "x²")
    assert.equal(typed("10\\^{-12}"), "10⁻¹²")
    assert.equal(typed("U\\^{(l)}"), "U⁽ˡ⁾")
    assert.equal(typed("ω\\_n"), "ωₙ")
    assert.equal(typed("x\\dot"), "ẋ")
})

test("anything else stays as it is, and Tab is Tab", () => {
    for (const line of ["", "in", "x \\", "A \\ B", "\\unknown", "x^2", "x_0", "\\^{ab}", "\\^{}", "\\in "]) {
        assert.equal(typed(line), null, line)
    }
})

test("the list opens at \\ with the commands that begin so", () => {
    assert.deepEqual(begun("i \\in", symbols).commands, ["\\in", "\\int", "\\infty"])
    assert.equal(begun("\\", symbols).commands.length, Object.keys(symbols).length)
    assert.ok(begun("x\\^", symbols).commands.every(c => c.startsWith("\\^")))
    assert.equal(begun("i in", symbols), null)
})

// VS Code in what the extension uses of it
function stub(line, languageId = "math") {
    const commands = {}, context = {}, edits = []
    const end = { line: 0, character: line.length, translate: (_, n) => ({ line: 0, character: line.length + n }) }
    const document = { languageId, lineAt: () => ({ text: line }) }
    const editor = { document, selections: [{ isEmpty: true, active: end }] }
    const disposable = {}
    let provider
    const vscode = {
        Range: class { constructor(from, to) { Object.assign(this, { from, to }) } },
        CompletionItem: class { constructor(label, kind) { Object.assign(this, { label, kind }) } },
        CompletionItemKind: { Text: 0 },
        commands: {
            executeCommand: (_, key, value) => { context[key] = value },
            registerTextEditorCommand: (name, run) => { commands[name] = run; return disposable }
        },
        languages: { registerCompletionItemProvider: (_, p) => { provider = p; return disposable } },
        window: {
            activeTextEditor: editor,
            onDidChangeTextEditorSelection: () => disposable,
            onDidChangeActiveTextEditor: () => disposable
        }
    }
    const Module = require("node:module")
    const load = Module._load
    Module._load = function (request, ...rest) {
        if (request === "vscode") return vscode
        // the packaged extension has its copy of the table beside it (package.sh)
        if (request === "./latex-symbols.json") return symbols
        return load.call(this, request, ...rest)
    }
    try {
        delete require.cache[require.resolve("../vscode/extension")]
        require("../vscode/extension").activate({ subscriptions: [] })
    } finally {
        Module._load = load
    }
    const tab = () => commands["moquiMath.writeSymbol"](editor, { replace: (r, t) => edits.push([r.from.character, r.to.character, t]) })
    return { context, edits, tab, list: () => provider.provideCompletionItems(document, end) }
}

test("in the editor, Tab is the extension's only after a command of a .math file", () => {
    const after = stub("∀ i \\in")
    assert.equal(after.context["moquiMath.atCommand"], true)
    after.tab()
    assert.deepEqual(after.edits, [[4, 7, "∈"]])
    assert.equal(after.list().find(i => i.label.label === "\\infty").insertText, "∞")
    assert.equal(stub("∀ i in").context["moquiMath.atCommand"], false)
    assert.equal(stub("\\in", "latex").context["moquiMath.atCommand"], false)
})

test("the extension names files and settings that exist", () => {
    const p = JSON.parse(read("editor/vscode/package.json"))
    assert.deepEqual(p.contributes.languages[0].extensions, [".math"])
    JSON.parse(read("editor/vscode/language-configuration.json"))
    JSON.parse(read("editor/math.tmLanguage.json"))
    const script = read("editor/vscode/package.sh")
    for (const f of ["language-configuration.json", "extension.js", "symbols.js"]) {
        assert.ok(fs.existsSync(path.join(root, "editor/vscode", f)) && script.includes(f), f)
    }
})
