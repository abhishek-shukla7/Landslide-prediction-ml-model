async function getData() {
    try {
        const response = await fetch("http://127.0.0.1:5000/predict");
        const data = await response.json();

        console.log("API:", data);

        // ✅ 1. HIDE LOADER (IMPORTANT FIX)
        document.getElementById("loading").classList.add("hidden");

        // ✅ 2. REMOVE SKELETON LOADING
        document.getElementById("moist-val").classList.remove("ske");
        document.getElementById("vibr-val").classList.remove("ske");
        document.getElementById("risk-val").classList.remove("ske");

        // ✅ 3. SHOW VALUES
        document.getElementById("moist-val").innerText = data.moisture.toFixed(2);
        document.getElementById("vibr-val").innerText = data.vibration.toFixed(2);

        // ✅ 4. UPDATE BARS
        document.getElementById("moist-bar").style.width = (data.moisture * 100) + "%";
        document.getElementById("vibr-bar").style.width = (data.vibration * 20) + "%";

        // ✅ 5. RISK STATUS
        const riskEl = document.getElementById("risk-val");
        riskEl.innerText = data.prediction;

        if (data.prediction === "HIGH RISK") {
            riskEl.classList.add("risk");
            riskEl.classList.remove("safe");
        } else {
            riskEl.classList.add("safe");
            riskEl.classList.remove("risk");
        }

        // ✅ 6. TIMESTAMP
        document.querySelector("#timestamp span").innerText =
            new Date().toLocaleTimeString();

        // ✅ 7. BUZZER LOGIC
        if (data.prediction === "HIGH RISK") {
            document.getElementById("buzz-dot").classList.add("on");
            document.getElementById("buzz-dot").classList.remove("off");

            document.getElementById("buzz-state").innerText = "ON";
        } else {
            document.getElementById("buzz-dot").classList.add("off");
            document.getElementById("buzz-dot").classList.remove("on");

            document.getElementById("buzz-state").innerText = "OFF";
        }

    } catch (error) {
        console.error(error);

        // ❌ SHOW ERROR
        document.getElementById("loading").innerText = "❌ Backend not reachable";
        document.getElementById("err-banner").classList.add("show");
        document.getElementById("err-msg").innerText = "Failed to fetch data";
    }
}

// Run on load
getData();

// Refresh button
document.getElementById("btn-refresh").addEventListener("click", getData);

// 🔥 OPTIONAL AUTO REFRESH
setInterval(getData, 5000);