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
  });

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
