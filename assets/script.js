(function () {
    const parentDoc = window.parent.document;

    // Smoothly scroll to the diagnosis result when it appears
    const resultEl = parentDoc.getElementById("diagnosis-result");
    if (resultEl) {
        setTimeout(() => {
            resultEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 180);
    }
})();