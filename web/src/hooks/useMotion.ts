import { useCallback, useEffect, useRef, useState, type MouseEvent } from 'react';

export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = () => setReduced(mq.matches);
    onChange();
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return reduced;
}

export function useMagnetic<T extends HTMLElement>(disabled: boolean, strength = 0.22) {
  const ref = useRef<T | null>(null);

  const onMouseMove = useCallback(
    (e: MouseEvent<T>) => {
      if (disabled || !ref.current) return;
      if (typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches) {
        return;
      }
      const rect = ref.current.getBoundingClientRect();
      const dx = (e.clientX - (rect.left + rect.width / 2)) * strength;
      const dy = (e.clientY - (rect.top + rect.height / 2)) * strength;
      const cx = Math.max(-6, Math.min(6, dx));
      const cy = Math.max(-5, Math.min(5, dy));
      ref.current.style.transform = `translate3d(${cx.toFixed(1)}px, ${cy.toFixed(1)}px, 0)`;
    },
    [disabled, strength],
  );

  const onMouseLeave = useCallback(() => {
    if (ref.current) {
      ref.current.style.transform = 'translate3d(0, 0, 0)';
    }
  }, []);

  useEffect(() => {
    if (disabled && ref.current) {
      ref.current.style.transform = '';
    }
  }, [disabled]);

  return { ref, onMouseMove, onMouseLeave };
}

export function useSpotlight<T extends HTMLElement>(disabled: boolean) {
  const onMouseMove = useCallback(
    (e: MouseEvent<T>) => {
      if (disabled) return;
      const el = e.currentTarget;
      const rect = el.getBoundingClientRect();
      el.style.setProperty('--mx', `${(e.clientX - rect.left).toFixed(0)}px`);
      el.style.setProperty('--my', `${(e.clientY - rect.top).toFixed(0)}px`);
    },
    [disabled],
  );

  return { onMouseMove };
}

export function useCountUp(target: number, enabled: boolean, durationMs = 520): number {
  const [display, setDisplay] = useState(target);
  const prevRef = useRef(target);

  useEffect(() => {
    if (!enabled) {
      prevRef.current = target;
      setDisplay(target);
      return;
    }
    const startVal = prevRef.current;
    if (Math.abs(target - startVal) < 1e-9) {
      setDisplay(target);
      return;
    }

    let rafId = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / durationMs);
      const eased = 1 - Math.pow(1 - p, 3);
      const val = startVal + (target - startVal) * eased;
      setDisplay(val);
      if (p < 1) {
        rafId = window.requestAnimationFrame(tick);
      } else {
        prevRef.current = target;
      }
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      prevRef.current = target;
    };
  }, [target, enabled, durationMs]);

  return display;
}
