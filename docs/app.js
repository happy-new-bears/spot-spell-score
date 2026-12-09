"use strict";

const player = document.getElementById("demo-player");
const source = player.querySelector("source");
const choices = [...document.querySelectorAll(".demo-choice")];

choices.forEach((button) => {
  button.addEventListener("click", () => {
    if (button.getAttribute("aria-pressed") === "true") return;
    const resume = !player.paused;
    player.pause();
    choices.forEach((choice) => choice.setAttribute("aria-pressed", String(choice === button)));
    source.src = button.dataset.video;
    player.poster = button.dataset.poster;
    player.setAttribute("aria-label", button.dataset.label + " score-sheet walkthrough");
    document.getElementById("demo-current").textContent = button.dataset.label;
    player.querySelector("a").href = button.dataset.video;
    player.load();
    if (resume) player.play().catch(() => {});
  });
});

const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(tab, focus = false) {
  tabs.forEach((candidate) => {
    const active = candidate === tab;
    candidate.setAttribute("aria-selected", String(active));
    candidate.tabIndex = active ? 0 : -1;
    document.getElementById(candidate.getAttribute("aria-controls")).hidden = !active;
  });
  if (focus) tab.focus();
}
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    let target;
    if (event.key === "ArrowRight") target = tabs[(index + 1) % tabs.length];
    if (event.key === "ArrowLeft") target = tabs[(index + tabs.length - 1) % tabs.length];
    if (event.key === "Home") target = tabs[0];
    if (event.key === "End") target = tabs[tabs.length - 1];
    if (target) {
      event.preventDefault();
      selectTab(target, true);
    }
  });
});

const dialog = document.getElementById("figure-dialog");
document.querySelectorAll("[data-figure]").forEach((button) => {
  button.addEventListener("click", () => {
    const expanded = document.getElementById("enlarged-figure");
    expanded.src = button.dataset.figure;
    expanded.alt = button.querySelector("img").alt;
    dialog.showModal();
  });
});
document.getElementById("close-figure").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) {
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  }
});

function resourceLink(id, url, label) {
  if (!url) return;
  const link = document.createElement("a");
  link.id = id;
  link.className = "pill";
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener";
  link.textContent = label;
  document.getElementById(id).replaceWith(link);
}

fetch("site.json")
  .then((response) => {
    if (!response.ok) throw new Error("Site metadata unavailable.");
    return response.json();
  })
  .then((site) => {
    const authors = document.getElementById("paper-authors");
    for (const author of site.authors) {
      const item = document.createElement("span");
      const name = document.createElement(author.url ? "a" : "span");
      name.textContent = author.name;
      if (author.url) {
        name.href = author.url;
        name.target = "_blank";
        name.rel = "noopener";
      }
      item.appendChild(name);
      const markers = (site.affiliations.length > 1 ? (author.affiliations || []).join(",") : "") + (author.equal_contribution ? "*" : "");
      if (markers) {
        const marker = document.createElement("sup");
        marker.textContent = markers;
        item.appendChild(marker);
      }
      authors.appendChild(item);
    }
    authors.hidden = site.authors.length === 0;
    const affiliations = document.getElementById("paper-affiliations");
    for (const affiliation of site.affiliations) {
      const line = document.createElement("p");
      if (site.affiliations.length > 1) {
        const marker = document.createElement("sup");
        marker.textContent = affiliation.id + " ";
        line.appendChild(marker);
      }
      line.appendChild(document.createTextNode(affiliation.name));
      affiliations.appendChild(line);
    }
    if (site.authors.some((author) => author.equal_contribution)) {
      const line = document.createElement("p");
      line.textContent = "* Equal contribution";
      affiliations.appendChild(line);
    }
    if (site.emails && site.emails.length) {
      const line = document.createElement("p");
      line.className = "paper-emails";
      for (const address of site.emails) {
        const link = document.createElement("a");
        link.href = "mailto:" + address;
        link.textContent = address;
        line.appendChild(link);
      }
      affiliations.appendChild(line);
    }
    affiliations.hidden = affiliations.children.length === 0;
    if (site.venue) {
      const venue = document.getElementById("paper-venue");
      venue.textContent = site.venue;
      venue.hidden = false;
    }
    resourceLink("paper-pdf", site.pdf_url, "Paper PDF");
    resourceLink("paper-arxiv", site.arxiv_url, "arXiv");
  })
  .catch((error) => console.error(error.message));

if ("IntersectionObserver" in window) {
  const navigation = [...document.querySelectorAll(".nav-links a")];
  const observer = new IntersectionObserver((entries) => {
    const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio);
    if (!visible.length) return;
    navigation.forEach((link) => {
      if (link.getAttribute("href") === "#" + visible[0].target.id) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }, { rootMargin: "-15% 0px -45% 0px", threshold: [0, 0.2, 0.5] });
  document.querySelectorAll("main > section[id]").forEach((section) => observer.observe(section));
}

