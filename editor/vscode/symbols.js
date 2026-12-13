// The commands before the cursor and what they write (Language.md 2.4). No dependency on VS Code: the tests read it.
"use strict"

const ONE = /\\(?:[A-Za-z]+|[\^_][^\s{}\\])$/
// `\^{-5}` and `\_{12}`: each character of the group by its own command
const GROUP = /\\([\^_])\{([^{}\\\s]*)\}$/

/** What the command at the end of `before` writes: `{ length, text }`, the length of the command; or null. */
function replacement(before, symbols) {
    const group = GROUP.exec(before)
    if (group) {
        const characters = [...group[2]].map(c => symbols["\\" + group[1] + c])
        if (!characters.length || characters.includes(undefined)) return null
        return { length: group[0].length, text: characters.join("") }
    }
    const one = ONE.exec(before)
    const text = one && symbols[one[0]]
    return text ? { length: one[0].length, text } : null
}

/** The commands that begin with the one being written at the end of `before`: `{ length, commands }`; or null. */
function begun(before, symbols) {
    const m = /\\(?:[A-Za-z]*|[\^_])$/.exec(before)
    if (!m) return null
    const commands = Object.keys(symbols).filter(c => c.startsWith(m[0]))
    return commands.length ? { length: m[0].length, commands } : null
}

module.exports = { replacement, begun }
