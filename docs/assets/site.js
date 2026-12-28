(function () {
  "use strict";

  var root = document.documentElement;
  var media = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  var manual = false;

  function systemTheme() {
    return media && media.matches ? "dark" : "light";
  }

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    var button = document.getElementById("theme-toggle");
    if (!button) {
      return;
    }
    var word = button.querySelector(".theme-word");
    if (word) {
      word.textContent = theme === "dark" ? "Dark" : "Light";
    }
    button.setAttribute(
      "aria-label",
      theme === "dark" ? "Dark theme active, switch to light" : "Light theme active, switch to dark"
    );
    button.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
  }

  applyTheme(systemTheme());

  if (media) {
    var onSystemChange = function (event) {
      if (!manual) {
        applyTheme(event.matches ? "dark" : "light");
      }
    };
    if (media.addEventListener) {
      media.addEventListener("change", onSystemChange);
    } else if (media.addListener) {
      media.addListener(onSystemChange);
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme(root.getAttribute("data-theme") || systemTheme());
    var button = document.getElementById("theme-toggle");
    if (button) {
      button.addEventListener("click", function () {
        manual = true;
        applyTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
      });
    }
    markAtTop();
    brandCameo();
  });

  var CAMEO_RATE = 0.2;
  var CAMEO_KEY = "moonrl-brand-cameo";
  var CAMEO_MARK = '<g transform="translate(32 33.4)"><path d="M5.20 -22.92 A 23.5 23.5 0 0 1 22.45 6.96" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/><path d="M17.25 15.96 A 23.5 23.5 0 0 1 -17.25 15.96" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/><path d="M-22.45 6.96 A 23.5 23.5 0 0 1 -5.20 -22.92" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/><circle cx="0.00" cy="-23.50" r="4.5" fill="var(--accent)"/><circle cx="20.35" cy="11.75" r="3.4" fill="none" stroke="var(--ink)" stroke-width="2.2"/><circle cx="-20.35" cy="11.75" r="3.4" fill="none" stroke="var(--ink)" stroke-width="2.2"/><polygon points="0.00,0.00 -11.95,-6.90 0.00,-13.80 11.95,-6.90" fill="var(--ink)"/><polygon points="0.00,0.00 -11.95,-6.90 -11.95,6.90 0.00,13.80" fill="var(--ink)"/><polygon points="0.00,0.00 11.95,-6.90 11.95,6.90 0.00,13.80" fill="var(--ink)"/><path d="M0 0 L-11.95 -6.90 M0 0 L11.95 -6.90 M0 0 L0.00 13.80" fill="none" stroke="var(--bg)" stroke-width="2.4" stroke-linecap="round"/></g>';

  function cameoRoll() {
    try {
      var stored = window.sessionStorage.getItem(CAMEO_KEY);
      if (stored === "solid" || stored === "ring") {
        return stored;
      }
      var pick = Math.random() < CAMEO_RATE ? "solid" : "ring";
      window.sessionStorage.setItem(CAMEO_KEY, pick);
      return pick;
    } catch (error) {
      return Math.random() < CAMEO_RATE ? "solid" : "ring";
    }
  }

  function brandCameo() {
    var brand = document.querySelector(".brand");
    var svg = brand && brand.querySelector("svg");
    if (!svg || cameoRoll() !== "solid") {
      return;
    }
    svg.innerHTML = CAMEO_MARK;
    brand.setAttribute("data-brand", "solid-cube");
  }

  function markAtTop() {
    root.classList.toggle("at-top", (window.scrollY || window.pageYOffset || 0) <= 0);
  }

  window.addEventListener("scroll", markAtTop, { passive: true });
  window.addEventListener("resize", markAtTop, { passive: true });
  if (document.readyState !== "loading") {
    markAtTop();
  }

  document.addEventListener("dragstart", function (event) {
    var target = event.target;
    if (target && target.closest && target.closest("pre, input, textarea")) {
      return;
    }
    event.preventDefault();
  });

  document.addEventListener("keydown", function (event) {
    if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "a") {
      return;
    }
    var target = event.target;
    var tag = target && target.tagName ? target.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || (target && target.isContentEditable)) {
      return;
    }
    event.preventDefault();
    var selection = window.getSelection ? window.getSelection() : null;
    var pre = null;
    if (target && target.closest) {
      pre = target.closest("pre");
    }
    if (!pre && selection && selection.anchorNode) {
      var anchor = selection.anchorNode;
      var anchorElement = anchor.nodeType === 1 ? anchor : anchor.parentElement;
      if (anchorElement && anchorElement.closest) {
        pre = anchorElement.closest("pre");
      }
    }
    if (pre) {
      var range = document.createRange();
      range.selectNodeContents(pre);
      selection.removeAllRanges();
      selection.addRange(range);
    } else if (selection) {
      selection.removeAllRanges();
    }
  });
})();
