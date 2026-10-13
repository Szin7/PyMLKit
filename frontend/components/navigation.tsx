"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
export default function Navigation() {
  const path = usePathname();
  return (
    <header className="nav-shell">
      <nav className="nav-inner" aria-label="Main navigation">
        <Link href="/" className="brand">
          <span className="brand-mark">μ</span> PyMLKit{" "}
          <span className="version">/ 01</span>
        </Link>
        <div className="nav-links">
          {[
            ["/", "Overview"],
            ["/playground", "Playground"],
            ["/race", "Race mode"],
          ].map(([href, label]) => (
            <Link
              key={href}
              href={href}
              className={path === href ? "active" : ""}
              aria-current={path === href ? "page" : undefined}
            >
              {label}
            </Link>
          ))}
        </div>
        <span className="nav-note">
          <i className="status-dot" /> From scratch. In the open.
        </span>
      </nav>
    </header>
  );
}
