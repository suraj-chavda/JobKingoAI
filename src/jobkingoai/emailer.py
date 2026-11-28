"""SMTP Auto-Mailer & Dry-Run Outbox for single and bulk job applications."""

from __future__ import annotations

import re
import smtplib
from datetime import datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from pathlib import Path
from typing import Optional, Tuple

from jobkingoai.config import get_outbox_dir
from jobkingoai.models import SMTPConfig
from jobkingoai.validator import find_placeholders


def _build_message(
    smtp_cfg: SMTPConfig,
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Optional[Path] = None,
    candidate_name: str = "",
    reply_to: str = "",
) -> MIMEMultipart:
    msg = MIMEMultipart()
    sender_name = smtp_cfg.from_name or candidate_name or "Job Applicant"
    msg["From"] = formataddr((sender_name, smtp_cfg.username or reply_to or "applicant@localhost"))
    msg["To"] = to_email
    msg["Subject"] = subject
    if reply_to:
        msg["Reply-To"] = reply_to

    msg.attach(MIMEText(body, "plain", "utf-8"))

    if attachment_path and Path(attachment_path).exists():
        path = Path(attachment_path)
        with path.open("rb") as fh:
            part = MIMEApplication(fh.read(), Name=path.name)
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
        return False, f"SMTP error: {exc}"


def send_application_email(
    smtp_cfg: SMTPConfig,
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Optional[Path] = None,
    candidate_name: str = "",
    candidate_email: str = "",
) -> Tuple[bool, str]:
    """Send an application email via SMTP, or save to Dry-Run outbox when dry_run=True."""
    if not to_email or "@" not in to_email:
        return False, "Invalid or missing company email address."

    placeholders = find_placeholders(f"{subject}\n{body}")
    if placeholders:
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
        out_path.write_text(
            f"TO: {to_email}\nSUBJECT: {subject}\nATTACHMENT: {attachment_path or 'None'}\n\n{body}\n",
            encoding="utf-8",
        )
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
        return True, f"Email sent to {to_email}"
    except Exception as exc:
        return False, f"Failed to send email: {exc}"
