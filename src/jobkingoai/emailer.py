"""SMTP Auto-Mailer & Dry-Run Outbox for single and bulk job applications."""

from __future__ import annotations

import html
import re
import smtplib
from datetime import datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, formatdate, make_msgid
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import quote

from jobkingoai.config import get_outbox_dir
from jobkingoai.logging_config import get_logger
from jobkingoai.models import SMTPConfig
from jobkingoai.validator import find_placeholders, verify_recruiter_email

logger = get_logger("jobkingoai.emailer")


def _body_to_html(body: str) -> str:
    escaped = html.escape(body.strip())
    paragraphs = [f"<p>{p.replace(chr(10), '<br>')}</p>" for p in escaped.split("\n\n") if p.strip()]
    joined = "\n".join(paragraphs) if paragraphs else f"<p>{escaped}</p>"
    return (
        "<!DOCTYPE html><html><body style=\"font-family: -apple-system, BlinkMacSystemFont, "
        "'Segoe UI', Roboto, Arial, sans-serif; line-height: 1.5; color: #111827;\">"
        f"{joined}</body></html>"
    )


def _build_message(
    smtp_cfg: SMTPConfig,
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Optional[Path] = None,
    candidate_name: str = "",
    reply_to: str = "",
) -> MIMEMultipart:
    msg = MIMEMultipart("mixed")
    sender_name = smtp_cfg.from_name or candidate_name or "Job Applicant"
    sender_email = smtp_cfg.username or reply_to or "applicant@localhost"
    domain = sender_email.split("@")[-1] if "@" in sender_email else "localhost"

    msg["From"] = formataddr((sender_name, sender_email))
    msg["To"] = to_email.strip()
    msg["Subject"] = subject.strip()
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain=domain)
    if reply_to:
        msg["Reply-To"] = reply_to.strip()

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(body, "plain", "utf-8"))
    alt.attach(MIMEText(_body_to_html(body), "html", "utf-8"))
    msg.attach(alt)

    if attachment_path and Path(attachment_path).exists():
        path = Path(attachment_path)
        with path.open("rb") as fh:
            part = MIMEApplication(fh.read(), _subtype="pdf", Name=path.name)
        part["Content-Disposition"] = f'attachment; filename="{path.name}"'
        msg.attach(part)
    return msg


def test_smtp_connection(smtp_cfg: SMTPConfig) -> Tuple[bool, str]:
    """Verify SMTP host, port, and credentials without sending an email."""
    if not smtp_cfg.is_configured():
        return False, "SMTP host, username, and password are required."
    try:
        if smtp_cfg.port == 465:
            server = smtplib.SMTP_SSL(smtp_cfg.host, smtp_cfg.port, timeout=15)
        else:
            server = smtplib.SMTP(smtp_cfg.host, smtp_cfg.port, timeout=15)
            if smtp_cfg.use_tls:
                server.starttls()
        with server:
            server.login(smtp_cfg.username, smtp_cfg.password)
        return True, f"SMTP login succeeded for {smtp_cfg.username} ({smtp_cfg.host}:{smtp_cfg.port})"
    except Exception as exc:
        logger.warning(f"SMTP test failed: {exc}")
        return False, f"SMTP error: {exc}"


def send_application_email(
    smtp_cfg: SMTPConfig,
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Optional[Path] = None,
    candidate_name: str = "",
    candidate_email: str = "",
    verify_dns: bool = False,
) -> Tuple[bool, str]:
    """Send an application email via SMTP, or save RFC822 .eml preview when dry_run=True."""
    email_ok, email_reason = verify_recruiter_email(to_email, check_dns=verify_dns)
    if not email_ok:
        logger.warning("Recruiter email verification failed", extra={"to_email": to_email})
        return False, f"Blocked: {email_reason}"

    placeholders = find_placeholders(f"{subject}\n{body}")
    if placeholders:
        logger.warning("Blocked email containing placeholders", extra={"to_email": to_email})
        return (
            False,
            f"Blocked: email contains unresolved placeholder(s): {', '.join(placeholders[:5])}",
        )

    msg = _build_message(
        smtp_cfg=smtp_cfg,
        to_email=to_email,
        subject=subject,
        body=body,
        attachment_path=attachment_path,
        candidate_name=candidate_name,
        reply_to=candidate_email,
    )

    if smtp_cfg.dry_run:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_to = re.sub(r"[^a-zA-Z0-9._-]+", "_", to_email)
        out_path = get_outbox_dir() / f"dryrun_{safe_to}_{ts}.eml"
        out_path.write_text(msg.as_string(), encoding="utf-8")
        logger.info("Saved dry-run MIME email", extra={"to_email": to_email, "status": "Dry-Run"})
        return True, f"Dry-Run preview saved: {out_path.name}"

    if not smtp_cfg.is_configured():
        return False, "SMTP is not configured. Enter SMTP credentials in Settings or enable Dry-Run."

    try:
        if smtp_cfg.port == 465:
            server = smtplib.SMTP_SSL(smtp_cfg.host, smtp_cfg.port, timeout=20)
        else:
            server = smtplib.SMTP(smtp_cfg.host, smtp_cfg.port, timeout=20)
            if smtp_cfg.use_tls:
                server.starttls()
        with server:
            server.login(smtp_cfg.username, smtp_cfg.password)
            server.send_message(msg)
        logger.info("Sent application email", extra={"to_email": to_email, "status": "Emailed"})
        return True, f"Email sent to {to_email}"
    except Exception as exc:
        logger.error(f"Failed to send email: {exc}", extra={"to_email": to_email, "status": "Failed"})
        return False, f"Failed to send email: {exc}"


def build_mailto_url(to_email: str, subject: str, body: str) -> Tuple[bool, str]:
    """Build a placeholder-free mailto: URI for opening in the user's local/mobile mail app."""
    email_ok, email_reason = verify_recruiter_email(to_email, check_dns=False)
    if not email_ok:
        return False, f"Blocked: {email_reason}"
    placeholders = find_placeholders(f"{subject}\n{body}")
    if placeholders:
        return False, f"Blocked: unresolved placeholder(s): {', '.join(placeholders[:5])}"
    uri = (
        f"mailto:{quote(to_email.strip())}"
        f"?subject={quote(subject.strip())}"
        f"&body={quote(body.strip())}"
    )
    return True, uri


def build_gmail_compose_url(to_email: str, subject: str, body: str) -> Tuple[bool, str]:
    """Build a placeholder-free Gmail web compose URL."""
    email_ok, email_reason = verify_recruiter_email(to_email, check_dns=False)
    if not email_ok:
        return False, f"Blocked: {email_reason}"
    placeholders = find_placeholders(f"{subject}\n{body}")
    if placeholders:
        return False, f"Blocked: unresolved placeholder(s): {', '.join(placeholders[:5])}"
    url = (
        "https://mail.google.com/mail/?view=cm&fs=1"
        f"&to={quote(to_email.strip())}"
        f"&su={quote(subject.strip())}"
        f"&body={quote(body.strip())}"
    )
    return True, url
