// frontend/main.js
// Unified frontend script for AI Study Planner
// - Uses Firebase client auth if firebaseConfig is provided (safe to include in frontend).
// - Falls back to backend-managed auth endpoints (/auth/login, /auth/signup) if firebaseConfig is left as placeholders.
// - Talks to backend API at backendBase (change if needed).

// ======= EDIT THIS: paste your Firebase Web config here if you will use Firebase client SDK =======
// If you don't want to use Firebase client SDK, leave values as placeholders or empty strings.
const firebaseConfig = {
  apiKey: "AIzaSyDr0sRE54kSjEF5rAFTUUF7kES9pddM0sI",
  authDomain: "deep-e5547.firebaseapp.com",
  projectId: "deep-e5547",
  storageBucket: "deep-e5547.firebasestorage.app",
  messagingSenderId: "252537751154",
  appId: "1:252537751154:web:a7d47e66184246b2fb24eb",
  measurementId: "G-5X4PGF2RS7"
};
// ================================================================================================

const usingFirebase = firebaseConfig && firebaseConfig.apiKey && !firebaseConfig.apiKey.startsWith("YOUR_");

if (usingFirebase) {
  try {
    firebase.initializeApp(firebaseConfig);
    console.log("Firebase client SDK initialized.");
  } catch (e) {
    console.warn("Firebase init failed:", e);
  }
}

const auth = usingFirebase ? firebase.auth() : null;
const dbClient = usingFirebase ? firebase.firestore() : null;

// Backend base URL — change if your backend runs elsewhere
const backendBase = window.backendBase || "http://localhost:5001";

// UI elements
const btnLogin = document.getElementById("btnLogin");
const emailEl = document.getElementById("email");
const pwEl = document.getElementById("password");
const userInfo = document.getElementById("userInfo");
const authCard = document.getElementById("auth");
const mainDiv = document.getElementById("main");
const parsedDiv = document.getElementById("parsed");
const taskText = document.getElementById("taskText");
const btnParse = document.getElementById("btnParse");
const output = document.getElementById("output");
const btnTrainClassifier = document.getElementById("btnTrainClassifier");
const btnTrainRL = document.getElementById("btnTrainRL");

// ensure predict button exists
let btnPredict = document.getElementById("btnPredict");
if (!btnPredict) {
  btnPredict = document.createElement("button");
  btnPredict.id = "btnPredict";
  btnPredict.innerText = "Predict Label";
  btnParse.parentNode.appendChild(btnPredict);
}

// Helper - show / hide
function showMainForUser(displayName) {
  if (userInfo) userInfo.innerText = "Logged in as " + (displayName || "user");
  if (authCard) authCard.style.display = "none";
  if (mainDiv) mainDiv.style.display = "block";
}
function hideMainShowAuth() {
  if (authCard) authCard.style.display = "block";
  if (mainDiv) mainDiv.style.display = "none";
}

// Determine auth mode and initial UI state
if (usingFirebase && auth) {
  auth.onAuthStateChanged((user) => {
    if (user) {
      showMainForUser(user.email || user.uid);
    } else {
      hideMainShowAuth();
    }
  });
} else {
  // backend auth fallback uses sessionStorage to remember local dev user
  const devUser = sessionStorage.getItem("dev_user_email");
  if (devUser) {
    showMainForUser(devUser);
  } else {
    hideMainShowAuth();
  }
}

// Loading helper
function setLoading(el, yes=true, text="Loading...") {
  if (!el) return;
  if (yes) {
    el._old = el.innerText;
    el.innerText = text;
    el.disabled = true;
  } else {
    el.disabled = false;
    if (el._old !== undefined) el.innerText = el._old;
  }
}

// Utility: show json in output area
function showOutput(obj) {
  output.innerText = JSON.stringify(obj, null, 2);
}

// Dev convenience for LLM key storage (only for local/dev)
function storeApiKeyLocal(key) {
  try { localStorage.setItem("LLM_API_KEY", key); } catch(e) { console.warn(e); }
}
function getApiKeyLocal() {
  try { return localStorage.getItem("LLM_API_KEY"); } catch(e) { return null; }
}
function removeApiKeyLocal() { try { localStorage.removeItem("LLM_API_KEY"); } catch(e) {} }

// ---------- AUTH: handles both Firebase client and backend-managed auth ----------
btnLogin.onclick = async () => {
  const email = (emailEl.value || "").trim();
  const pw = pwEl.value || "";
  if (!email || !pw) { alert("Enter email and password."); return; }

  if (usingFirebase && auth) {
    // Firebase client flow
    setLoading(btnLogin, true, "Authenticating...");
    try {
      try {
        const signIn = await auth.signInWithEmailAndPassword(email, pw);
        showMainForUser(signIn.user.email || signIn.user.uid);
      } catch (err) {
        // if sign-in fails, try signup
        const create = await auth.createUserWithEmailAndPassword(email, pw);
        showMainForUser(create.user.email || create.user.uid);
      }
    } catch (err) {
      alert("Firebase auth error: " + (err.message || err));
      console.error(err);
    } finally {
      setLoading(btnLogin, false);
    }
    return;
  }

  // Backend-managed auth fallback (no Firebase client)
  try {
    setLoading(btnLogin, true, "Logging in...");
    // Try login first
    const r = await fetch(`${backendBase}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",            // include HttpOnly session cookie support
      body: JSON.stringify({ email, password: pw })
    });
    const j = await r.json();
    if (r.ok) {
      sessionStorage.setItem("dev_user_email", email);
      showMainForUser(email);
      setLoading(btnLogin, false);
      return;
    }

    // if login failed due to invalid credentials, offer to signup
    if (j && j.error === "invalid_credentials") {
      if (confirm("User not found or wrong password. Create a new account?")) {
        const cr = await fetch(`${backendBase}/auth/signup`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ email, password: pw })
        });
        const cj = await cr.json();
        if (cr.ok) {
          // auto login after signup
          const relog = await fetch(`${backendBase}/auth/login`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            credentials: "include",
            body: JSON.stringify({ email, password: pw })
          });
          const r2 = await relog.json();
          if (relog.ok) {
            sessionStorage.setItem("dev_user_email", email);
            showMainForUser(email);
          } else {
            alert("Signup succeeded but login failed: " + JSON.stringify(r2));
          }
        } else {
          alert("Signup failed: " + JSON.stringify(cj));
        }
      }
    } else {
      alert("Login failed: " + JSON.stringify(j));
    }
  } catch (e) {
    alert("Auth request failed: " + (e.message || e));
    console.error(e);
  } finally {
    setLoading(btnLogin, false);
  }
};

// Optional logout (works for both)
window.logout = async function() {
  if (usingFirebase && auth) {
    await auth.signOut();
    hideMainShowAuth();
    return;
  }
  // backend: clear cookie by calling /auth/logout
  try {
    await fetch(`${backendBase}/auth/logout`, { method: "POST", credentials: "include" });
  } catch(e) { console.warn(e); }
  sessionStorage.removeItem("dev_user_email");
  hideMainShowAuth();
};

// ---------- PARSE TASK ----------
btnParse.onclick = async () => {
  const text = (taskText.value || "").trim();
  if (!text) { alert("Enter a task / request to parse."); return; }

  // get optional stored API key and model for dev convenience
  let api_key = getApiKeyLocal();
  let model = localStorage.getItem("LLM_MODEL") || null;

  if (!api_key) {
    const want = confirm("Paste an LLM API key for this browser session? (Dev only)");
    if (want) {
      const k = prompt("Paste LLM API key (dev only):", "");
      if (k) {
        api_key = k;
        if (confirm("Store key in localStorage for convenience? (Not secure; dev only)")) storeApiKeyLocal(k);
      }
      const m = prompt("Optional model id (or leave blank to use server default):", "");
      if (m) { model = m; localStorage.setItem("LLM_MODEL", m); }
    }
  }

  const body = { text };
  if (api_key) body.api_key = api_key;
  if (model) body.model = model;

  parsedDiv.innerText = "Parsing...";
  try {
    const r = await fetch(`${backendBase}/parse_task`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      credentials: usingFirebase ? "same-origin" : "include" // include cookie for backend auth
    });
    const j = await r.json();
    if (!r.ok) {
      parsedDiv.innerText = `Error: ${JSON.stringify(j, null, 2)}`;
    } else {
      parsedDiv.innerText = JSON.stringify(j, null, 2);
      // optionally auto-save parsed data to backend Firestore (server will store under user's tasks)
      if (confirm("Save parsed task to your account on the server? (requires backend Firestore configured)")) {
        const uid = (usingFirebase && auth && auth.currentUser) ? auth.currentUser.uid : sessionStorage.getItem("dev_user_email");
        if (!uid) {
          alert("No user session found to attach the task.");
        } else {
          const saveBody = Object.assign({}, j, { uid });
          try {
            const sr = await fetch(`${backendBase}/save_task`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(saveBody),
              credentials: usingFirebase ? "same-origin" : "include"
            });
            const sj = await sr.json();
            alert("Save response: " + JSON.stringify(sj));
          } catch (e) {
            alert("Save failed: " + (e.message || e));
          }
        }
      }
    }
  } catch (e) {
    parsedDiv.innerText = "Request failed: " + (e.message || e);
    console.error(e);
  }
};

// ---------- PREDICT CLASS ----------
btnPredict.onclick = async () => {
  const description = (taskText.value || "").trim();
  if (!description) { alert("Enter description to predict"); return; }
  const durationStr = prompt("Duration in minutes (e.g., 60):", "60");
  const duration = parseInt(durationStr || "60", 10);
  const priority = prompt("Priority (Low/Medium/High):", "Medium") || "Medium";

  output.innerText = "Predicting...";
  try {
    const r = await fetch(`${backendBase}/predict_class`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description, duration_mins: duration, priority }),
      credentials: usingFirebase ? "same-origin" : "include"
    });
    const j = await r.json();
    output.innerText = JSON.stringify(j, null, 2);
  } catch (e) {
    output.innerText = "Prediction error: " + (e.message || e);
  }
};

// ---------- TRAINING ----------
// these endpoints launch background tasks on the server
btnTrainClassifier.onclick = async () => {
  if (!confirm("Start classifier training on server? This may be heavy.")) return;
  setLoading(btnTrainClassifier, true, "Starting...");
  try {
    const r = await fetch(`${backendBase}/train_classifier`, {
      method: "POST",
      credentials: usingFirebase ? "same-origin" : "include"
    });
    const j = await r.json();
    showOutput(j);
  } catch (e) {
    showOutput({ error: String(e) });
  } finally {
    setLoading(btnTrainClassifier, false);
  }
};
btnTrainRL.onclick = async () => {
  if (!confirm("Start RL training on server?")) return;
  setLoading(btnTrainRL, true, "Starting RL...");
  try {
    const r = await fetch(`${backendBase}/train_rl`, {
      method: "POST",
      credentials: usingFirebase ? "same-origin" : "include"
    });
    const j = await r.json();
    showOutput(j);
  } catch (e) {
    showOutput({ error: String(e) });
  } finally {
    setLoading(btnTrainRL, false);
  }
};

// Simple initial UI state
output.innerText = "Ready.";
console.warn("DEV: Storing API keys in localStorage is insecure. Use server env vars in production.");
