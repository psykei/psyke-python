const byId = (id) => document.getElementById(id);
const score = (value) => value.toFixed(2);
function update() {
  let selected;
  if (byId("cat")) {
    const cat = Number(byId("cat").value);
    const dog = Number(byId("dog").value);
    const pet = Math.max(0.2, cat, dog);
    for (const [label, value] of Object.entries({ cat, dog, pet })) {
      byId(label + "-value").textContent = score(value);
    }
    byId("cat-path").classList.toggle("active", cat === pet);
    byId("dog-path").classList.toggle("active", dog === pet);
    byId("result").textContent =
      "Pet = max(0.20, " + score(cat) + ", " + score(dog) + ") = " + score(pet);
  } else {
    const length = Number(byId("length").value);
    byId("length-value").textContent = score(length) + " cm";
    selected = length <= 2.45 ? "Setosa" : length <= 4.85 ? "Versicolor" : "Virginica";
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
