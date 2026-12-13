// `\in` and Tab writes ∈ in a .math file; a list of the commands opens at `\`.
"use strict"
const vscode = require("vscode")
const { replacement, begun } = require("./symbols")
const symbols = require("./latex-symbols.json")

function before(document, position) {
    return document.lineAt(position.line).text.slice(0, position.character)
}

// the key of Tab is this command only where every cursor is after a command: elsewhere Tab is Tab
function update(editor) {
    const at = !!editor && editor.document.languageId === "math" && editor.selections.length > 0 &&
        editor.selections.every(s => s.isEmpty && replacement(before(editor.document, s.active), symbols))
    vscode.commands.executeCommand("setContext", "moquiMath.atCommand", at)
}

function activate(context) {
    context.subscriptions.push(
        vscode.commands.registerTextEditorCommand("moquiMath.writeSymbol", (editor, edit) => {
            for (const { active } of editor.selections) {
                const r = replacement(before(editor.document, active), symbols)
                if (r) edit.replace(new vscode.Range(active.translate(0, -r.length), active), r.text)
            }
        }),
        vscode.languages.registerCompletionItemProvider("math", {
            provideCompletionItems(document, position) {
                const b = begun(before(document, position), symbols)
                if (!b) return []
                const range = new vscode.Range(position.translate(0, -b.length), position)
                return b.commands.map(command => {
                    const item = new vscode.CompletionItem(
                        { label: command, description: symbols[command] }, vscode.CompletionItemKind.Text)
                    Object.assign(item, { insertText: symbols[command], filterText: command, range })
                    return item
                })
            }
        }, "\\", "^", "_"),
        vscode.window.onDidChangeTextEditorSelection(e => update(e.textEditor)),
        vscode.window.onDidChangeActiveTextEditor(update)
    )
    update(vscode.window.activeTextEditor)
}

module.exports = { activate, deactivate() {} }
