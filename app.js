const byId = (id) => document.getElementById(id);
const score = (value) => value.toFixed(2);
function update() {
  const length = Number(byId("length").value);
  byId("length-value").textContent = score(length) + " cm";
  const selected = length <= 2.45 ? "Setosa" : length <= 4.85 ? "Versicolor" : "Virginica";
  for (const species of ["Setosa", "Versicolor", "Virginica"]) {
    byId(species).classList.toggle("active", selected === species);
    byId(species + "-path").classList.toggle("active", selected === species);
  }
  const reason = {
    Setosa: "length ≤ 2.45",
    Versicolor: "2.45 < length ≤ 4.85",
    Virginica: "length > 4.85",
  };
  byId("result").textContent = selected + " · " + reason[selected] + " cm";
}
const sliders = document.querySelectorAll("input[type=range]");
sliders.forEach((slider) => slider.addEventListener("input", update));
byId("reset").addEventListener("click", () => {
  sliders.forEach((slider) => {
    slider.value = slider.defaultValue;
  });
  update();
});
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
update();

document.querySelectorAll("[data-length]").forEach((button) => {
  button.addEventListener("click", () => {
    byId("length").value = button.dataset.length;
    update();
    byId("length").focus({ preventScroll: true });
    byId("demo").scrollIntoView({ block: "center" });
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
