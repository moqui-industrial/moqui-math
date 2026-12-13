# Writing `.math` in an editor

- `math.tmLanguage.json`: the colours of the language, a TextMate grammar (VS Code, Sublime Text, JetBrains editors, GitHub).
- `latex-symbols.json`: each character of the language with its command, one per line. It is the one table: the extension,
  the test and the translator's hint (`M001`) read it.
- `vscode/`: the extension of VS Code.

## The VS Code extension

In a `.math` file, a command and Tab writes its character:

| Typed | Tab writes |
| --- | --- |
| `\forall i \in I` (Tab after each command) | `∀ i ∈ I` |
| `x \coloneqq A \otimes B` | `x ≔ A ⊗ B` |
| `\R\^{2}`, `10\^{-12}`, `U\^{(l)}` | `ℝ²`, `10⁻¹²`, `U⁽ˡ⁾` |
| `\omega\_n`, `c\_0` | `ωₙ`, `c₀` |
| `x\dot`, `A\hat` (the mark after its letter) | `ẋ`, `Â` |

`\` opens the list of the commands, narrowed as you type. The commands are those of LaTeX and `unicode-math`; where there is
none (`\R`, `\^2`, `\_n`) those of Julia's completion. After anything that is not a command Tab is Tab. A command left in the
file is the error `M001`, with the character to write; the ASCII equivalents of `docs/Language.md` 2.4 need no extension.

Build and install (Node 18 or later; `@vscode/vsce` is downloaded by `npx`):

```
editor/vscode/package.sh
code --install-extension editor/vscode/build/moqui-math.vsix
```

To try it: open a new file `try.math`, type `\forall`, Tab, ` i \in`, Tab, ` I`: the line reads `∀ i ∈ I`.

## Tests

```
node --test editor/test/*.test.js
```

No command twice; every character of `test/math` and of the examples of `docs/Language.md` has a command; what Tab writes and
where it stays Tab. That the translator accepts every character of the table is a test of its lexer (`cargo test` in
`crates/math-lang`).
