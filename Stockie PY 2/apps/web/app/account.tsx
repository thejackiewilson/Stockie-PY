"use client";

import { useState } from "react";
import { login, logout, signup, requestPasswordRecovery, updateUser } from "@netlify/identity";
import type { User } from "@netlify/identity";

type Props = { user: User | null; recovery: boolean; onRecoveryDone: () => void; onImport: () => void; busy: boolean };

export function Account({ user, recovery, onRecoveryDone, onImport, busy }: Props) {
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<"login" | "signup" | "forgot">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [working, setWorking] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setWorking(true);
    setMessage("");
    try {
      if (recovery) {
        await updateUser({ password });
        onRecoveryDone();
        setOpen(false);
      } else if (mode === "forgot") {
        await requestPasswordRecovery(email.trim());
        setMessage("If the address is registered, check your email for a recovery link.");
      } else if (mode === "signup") {
        await signup(email.trim(), password);
        setMessage("Check your email to confirm your account, then sign in.");
      } else {
        await login(email.trim(), password);
        setOpen(false);
      }
      setPassword("");
    } catch {
      setMessage("Could not complete the request. Check your details and try again.");
    } finally {
      setWorking(false);
    }
  }
  return (
    <div className="account">
      <button type="button" className="outlined" onClick={() => { setOpen(!open); setMessage(""); }} aria-expanded={open || recovery}>
        {user ? "Account" : "Sign in"}
      </button>
      {(open || recovery) && (
        <div className="popover account-panel">
          {user && !recovery ? (
            <>
              <strong>{user.email}</strong>
              <small>Your watchlist syncs to your account.</small>
              <button type="button" disabled={busy} onClick={onImport}>Import this browser's watchlist</button>
              <button type="button" disabled={busy} onClick={async () => { try { await logout(); setOpen(false); } catch { setMessage("Could not sign out. Please try again."); } }}>Sign out</button>
              {message && <small role="status">{message}</small>}
            </>
          ) : (
            <>
              <strong>{recovery ? "Choose a new password" : mode === "signup" ? "Create an account" : mode === "forgot" ? "Reset password" : "Sign in"}</strong>
              <form onSubmit={submit}>
                {!recovery && <label>Email<input type="email" required value={email} autoComplete="email" onChange={(e) => setEmail(e.target.value)} /></label>}
                {(recovery || mode !== "forgot") && <label>Password<input type="password" required minLength={8} value={password} autoComplete={mode === "login" && !recovery ? "current-password" : "new-password"} onChange={(e) => setPassword(e.target.value)} /></label>}
                <button disabled={working} type="submit">{working ? "Please wait…" : recovery ? "Save password" : mode === "signup" ? "Create account" : mode === "forgot" ? "Send recovery link" : "Sign in"}</button>
              </form>
              {message && <small role="status">{message}</small>}
              {!recovery && <><button type="button" onClick={() => { setMode(mode === "signup" ? "login" : "signup"); setMessage(""); }}>{mode === "signup" ? "Already have an account? Sign in" : "Create an account"}</button><button type="button" onClick={() => { setMode("forgot"); setMessage(""); }}>Forgot password?</button></>}
            </>
          )}
        </div>
      )}
    </div>
  );
}
