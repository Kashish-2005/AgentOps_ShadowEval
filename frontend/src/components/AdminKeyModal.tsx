import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

interface AdminKeyModalProps {
  open: boolean;
  onClose: () => void;
  onSave: (key: string) => void;
  onClear?: () => void;
  hasExistingKey: boolean;
}

export function AdminKeyModal({
  open,
  onClose,
  onSave,
  onClear,
  hasExistingKey,
}: AdminKeyModalProps) {
  const [key, setKey] = useState("");
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setKey("");
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = key.trim();
    if (!trimmed) return;
    onSave(trimmed);
    onClose();
  }

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="modal-backdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
          role="presentation"
        >
          <motion.div
            className="modal"
            initial={{ opacity: 0, y: 12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.98 }}
            transition={{ duration: 0.18, ease: "easeOut" }}
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-labelledby="admin-key-title"
          >
            <h3 id="admin-key-title" className="modal__title">
              Admin Session
            </h3>
            <p className="modal__subtitle">
              Paste the admin API key for this browser session. It is kept in{" "}
              <span className="mono">sessionStorage</span> and cleared when you
              close the tab.
            </p>

            <form onSubmit={handleSubmit}>
              <input
                ref={inputRef}
                type="password"
                className="modal__input mono"
                placeholder="Admin API key"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                autoComplete="off"
                spellCheck={false}
                aria-label="Admin API key"
              />

              <div className="modal__actions">
                {hasExistingKey && onClear && (
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => {
                      onClear();
                      onClose();
                    }}
                  >
                    Sign out
                  </button>
                )}
                <button type="button" className="btn-ghost" onClick={onClose}>
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn-primary btn-primary--sm"
                  disabled={!key.trim()}
                >
                  Save
                </button>
              </div>
            </form>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
