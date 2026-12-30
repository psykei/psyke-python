const byId = (id) => document.getElementById(id);
const score = (value) => value.toFixed(2);

// iris_rules.py prints the clauses in this order. Combine repeated tests on
// one feature into a single interval, with an open lower and a closed upper end.
const rules = [
  { species: "Setosa", row: 6, when: { petal_length: [null, 2.45] } },
  {
    species: "Versicolor",
    row: 81,
    when: { petal_length: [2.45, 4.95], petal_width: [null, 1.7] },
  },
  {
    species: "Virginica",
    row: 123,
    when: { petal_length: [2.45, 4.95], petal_width: [1.7, null], sepal_width: [null, 2.85] },
  },
  {
    species: "Versicolor",
    row: 70,
    when: { petal_length: [2.45, 4.95], petal_width: [1.7, null], sepal_width: [2.85, null] },
  },
  {
    species: "Versicolor",
    row: 83,
    when: { petal_length: [4.95, null], petal_width: [null, 1.7], sepal_length: [null, 6.15] },
  },
  {
    species: "Virginica",
    row: 129,
    when: { petal_length: [4.95, null], petal_width: [null, 1.7], sepal_length: [6.15, null] },
  },
  {
    species: "Virginica",
    row: 130,
    when: { petal_length: [4.95, null], petal_width: [1.7, null] },
  },
];

const sliders = ["sepal_length", "sepal_width", "petal_length", "petal_width"].map(byId);
const flowers = {
  6: [4.6, 3.4, 1.4, 0.3],
  81: [5.5, 2.4, 3.7, 1.0],
  123: [6.3, 2.7, 4.9, 1.8],
  70: [5.9, 3.2, 4.8, 1.8],
  83: [6.0, 2.7, 5.1, 1.6],
  129: [7.2, 3.0, 5.8, 1.6],
  130: [7.4, 2.8, 6.1, 1.9],
  127: [6.1, 3.0, 4.9, 1.8],
  138: [6.0, 3.0, 4.8, 1.8],
};

function condition([feature, [min, max]]) {
  const name = byId(feature).labels[0].textContent;
  const item = document.createElement("li");
  const symbol = document.createElement("span");
  symbol.setAttribute("aria-hidden", "true");
  const words = document.createElement("span");
  words.className = "sr-only";
  if (min === null) {
    symbol.textContent = `${name} ≤ ${score(max)}`;
    words.textContent = `${name} at most ${score(max)} cm`;
  } else if (max === null) {
    symbol.textContent = `${name} > ${score(min)}`;
    words.textContent = `${name} above ${score(min)} cm`;
  } else {
    symbol.textContent = `${score(min)} < ${name.toLowerCase()} ≤ ${score(max)}`;
    words.textContent = `${name} above ${score(min)} cm and at most ${score(max)} cm`;
  }
  item.append(symbol, words);
  return item;
}

let activeRule;
function update() {
  const values = {};
  for (const slider of sliders) {
    values[slider.id] = slider.valueAsNumber;
    const value = score(slider.valueAsNumber) + " cm";
    byId(slider.id + "-value").textContent = value;
    slider.setAttribute("aria-valuetext", value);
  }
  const index = rules.findIndex(({ when }) =>
    Object.entries(when).every(
      ([feature, [min, max]]) =>
        (min === null || values[feature] > min) && (max === null || values[feature] <= max),
    ),
  );
  // Announce a changed rule once instead of repeating it at every slider step.
  if (activeRule === index) return;
  activeRule = index;
  const { species, when } = rules[index];
  byId("rule-number").textContent = `Rule ${index + 1} of ${rules.length}`;
  byId("result").textContent = species;
  byId("demo").dataset.species = species;
  byId("path").replaceChildren(...Object.entries(when).map(condition));
  for (const [i, button] of buttons.entries()) {
    if (i === index) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
}

function loadFlower(row) {
  sliders.forEach((slider, i) => {
    slider.value = flowers[row][i];
  });
  update();
}

const buttons = rules.map(({ row, species }, i) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = String(i + 1);
  button.title = `Rule ${i + 1} · ${species} · Iris row ${row}`;
  button.setAttribute("aria-label", button.title);
  button.addEventListener("click", () => loadFlower(row));
  byId("examples").append(button);
  return button;
});
sliders.forEach((slider) => slider.addEventListener("input", update));
byId("reset").addEventListener("click", () => loadFlower(123));
document.querySelectorAll("[data-row]").forEach((button) => {
  button.addEventListener("click", () => {
    loadFlower(button.dataset.row);
    sliders[0].focus({ preventScroll: true });
    byId("demo").scrollIntoView({ block: "center" });
  });
});
update();

document.querySelectorAll(".copy").forEach((button) => {
  button.addEventListener("click", async () => {
    const code = button.closest(".block").querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied ✓";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      button.textContent = "Selected";
    }
    setTimeout(() => {
      button.textContent = "Copy";
    }, 2000);
  });
});
// Keep links to the previous section working.
function redirectLegacySection() {
  if (location.hash === "#fairness") {
    history.replaceState(null, "", "#fidelity");
    byId("fidelity").scrollIntoView();
  }
}
window.addEventListener("hashchange", redirectLegacySection);
redirectLegacySection();
