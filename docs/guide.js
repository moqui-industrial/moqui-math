"use strict";

const all = selector => [...document.querySelectorAll(selector)];
const left = all(".mat.a span");
const right = all(".mat.b span");
const cells = all(".mat.c button");
function trace(index) {
    const row = Math.floor(index / 2);
    const col = index % 2;
    left.forEach((v, i) => v.classList.toggle("lit", Math.floor(i / 3) === row));
    right.forEach((v, i) => v.classList.toggle("lit", i % 2 === col));
    cells.forEach((v, i) => v.setAttribute("aria-pressed", String(i === index)));
    const terms = [0, 1, 2].map(i => left[3 * row + i].textContent + "×" + right[2 * i + col].textContent);
    document.querySelector(".calc output").textContent =
        "C[" + (row + 1) + ", " + (col + 1) + "] = " + terms.join(" + ") + " = " + cells[index].textContent;
}
cells.forEach((cell, index) => cell.addEventListener("click", () => trace(index)));
if (cells.length) trace(0);

for (const snippet of all(".snippet")) {
    const button = document.createElement("button");
    button.textContent = "Copy";
    button.onclick = async () => {
        const code = snippet.querySelector("code");
        try {
            await navigator.clipboard.writeText(code.textContent);
            button.textContent = "Copied";
        } catch {
            window.getSelection().selectAllChildren(code);
            button.textContent = "Selected";
        }
        setTimeout(() => button.textContent = "Copy", 1800);
    };
    snippet.querySelector(".caption").append(button);
}
const search = document.querySelector("input[type=search]");
if (search) {
    const sections = all(".book section, .example-entry");
    const links = all("aside nav a");
    const entries = sections.map(el => (el.dataset.search || el.innerText).toLowerCase());
    const filter = () => {
        const q = search.value.toLowerCase().trim();
        let count = 0;
        sections.forEach((el, i) => {
            el.hidden = !entries[i].includes(q);
            if (links[i]) links[i].hidden = el.hidden;
            if (!el.hidden) count++;
        });
        all(".example-group").forEach(group => group.hidden = !group.querySelector(".example-entry:not([hidden])"));
        document.getElementById("matches").textContent = q ? count + (count === 1 ? " match" : " matches") : "";
        window.scrollTo(0, 0);
    };
    search.addEventListener("input", filter);
    document.addEventListener("keydown", e => {
        if (e.key === "/" && e.target !== search && !e.ctrlKey && !e.metaKey) {
            e.preventDefault();
            search.focus();
        }
        if (e.key === "Escape") {
            search.value = "";
            filter();
            search.blur();
        }
    });
    if (links.length) {
        const current = () => {
            let at = sections.findIndex(el => !el.hidden);
            sections.forEach((el, i) => {
                if (!el.hidden && el.getBoundingClientRect().top <= 160) at = i;
            });
            links.forEach((link, i) => link.classList.toggle("current", i === at));
        };
        window.addEventListener("scroll", current, {passive: true});
        search.addEventListener("input", current);
        current();
    }
}
