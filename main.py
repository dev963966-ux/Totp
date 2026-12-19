#!/usr/bin/env python3
"""
Playwright Async + OpenCV (cv2) Instagram TOTP 2FA JSON API Server (pau.py)
---------------------------------------------------------------------------
Uses Playwright Async API natively inside aiohttp's asyncio loop.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import os
import re
import secrets
import time
import traceback
from typing import Any
from urllib.parse import quote, unquote
from aiohttp import web
import numpy as np
from playwright.async_api import async_playwright

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

API_HOST = "0.0.0.0"
API_PORT = 8081

AC_TWO_FACTOR_URL = "https://accountscenter.instagram.com/password_and_security/two_factor/"
TEMPLATE_DIR = "./totp_templates"
SCREENSHOT_DIR = "./totp_shots"

TOTP_PERIOD = 30
TOTP_DIGITS = 6
CHALLENGE_TTL_SEC = 300

UI_NOISE_SEEDS = {
    "LOGINANDSECURITY",
    "AUTHENTICATIONAPP",
    "TWOFACTORAUTHENTICATION",
    "GETSTARTED",
    "CONTINUE",
    "NEXT",
    "ENTERCODE",
    "COPYKEY",
    "DEVICEIDFETCHIGDID",
    "DEVICE_ID_FETCH_IG_DID",
}


def log_info(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def log_err(msg: str, exc: BaseException | None = None, show_tb: bool = False) -> None:
    print(f"[ERROR] {msg}", flush=True)
    if show_tb and exc is not None:
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        print(tb_str.rstrip(), flush=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_seed(raw: str) -> str:
    return re.sub(r"[^A-Za-z2-7]", "", raw).upper()


def is_valid_totp_seed(candidate: str) -> bool:
    cleaned = normalize_seed(candidate)
    if cleaned in UI_NOISE_SEEDS:
        return False
    return len(cleaned) in (16, 24, 32) or (16 <= len(cleaned) <= 32 and cleaned.endswith("="))


def totp_code(seed: str, at: float | None = None) -> str:
    cleaned = normalize_seed(seed)
    padded = cleaned + ("=" * ((8 - (len(cleaned) % 8)) % 8))
    key = base64.b32decode(padded, casefold=True)
    ts = time.time() if at is None else at
    counter = int(ts // TOTP_PERIOD)
    digest = hmac.new(key, counter.to_bytes(8, "big"), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    value = (
        ((digest[offset] & 0x7F) << 24)
        | ((digest[offset + 1] & 0xFF) << 16)
        | ((digest[offset + 2] & 0xFF) << 8)
        | (digest[offset + 3] & 0xFF)
    )
    return str(value % (10 ** TOTP_DIGITS)).zfill(TOTP_DIGITS)


def totp_seconds_left(at: float | None = None) -> int:
    ts = time.time() if at is None else at
    return TOTP_PERIOD - int(ts) % TOTP_PERIOD


def totp_uri(username: str, seed: str) -> str:
    label = quote(f"Instagram:{username}", safe="")
    clean_seed = normalize_seed(seed)
    return (
        f"otpauth://totp/{label}?secret={clean_seed}&issuer=Instagram"
        f"&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_PERIOD}"
    )


def parse_cookies_for_playwright(cookie_input: str) -> list[dict[str, Any]]:
    raw = cookie_input.strip()
    pairs: dict[str, str] = {}

    if raw and "=" not in raw and ";" not in raw:
        pairs["sessionid"] = raw
        uid = raw.split("%3A", 1)[0].split(":", 1)[0].strip()
        if uid.isdigit():
            pairs["ds_user_id"] = uid
    else:
        for part in raw.split(";"):
            part = part.strip()
            if "=" in part:
                k, v = part.split("=", 1)
                pairs[k.strip()] = v.strip()
        if "sessionid" in pairs and "ds_user_id" not in pairs:
            uid = pairs["sessionid"].split("%3A", 1)[0].split(":", 1)[0].strip()
            if uid.isdigit():
                pairs["ds_user_id"] = uid

    pw_cookies: list[dict[str, Any]] = []
    for name, value in pairs.items():
        if not value:
            continue
        pw_cookies.append(
            {
                "name": name,
                "value": value,
                "domain": ".instagram.com",
                "path": "/",
                "httpOnly": name == "sessionid",
                "secure": True,
                "sameSite": "None",
            }
        )
    return pw_cookies


def parse_proxy_for_playwright(raw_proxy: str) -> dict[str, str] | None:
    raw = raw_proxy.strip()
    if not raw:
        return None
    scheme = "http"
    rest = raw
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        scheme = scheme.lower().strip()

    if "@" not in rest:
        parts = rest.split(":")
        if len(parts) == 4:
            host, port, user, password = parts
            rest = f"{user}:{password}@{host}:{port}"
        elif len(parts) == 2:
            host, port = parts
            rest = f"{host}:{port}"
        else:
            raise ValueError(f"Unsupported proxy format: {raw_proxy}")

    proxy_dict: dict[str, str] = {"server": f"{scheme}://{rest.split('@')[-1]}"}
    if "@" in rest:
        creds = rest.split("@", 1)[0]
        if ":" in creds:
            u, p = creds.split(":", 1)
            proxy_dict["username"] = u
            proxy_dict["password"] = p
    return proxy_dict


class AsyncCv2VisualMapper:
    def __init__(self, template_dir: str = TEMPLATE_DIR) -> None:
        self.template_dir = template_dir
        self.available = cv2 is not None

    async def _screenshot_bgr(self, page: Any) -> np.ndarray | None:
        if not self.available:
            return None
        png_bytes = await page.screenshot(type="png")
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    async def find_template(
        self, page: Any, template_name: str, threshold: float = 0.82
    ) -> tuple[int, int] | None:
        if not self.available:
            return None
        tpl_path = os.path.join(self.template_dir, template_name)
        if not os.path.exists(tpl_path):
            return None

        screen = await self._screenshot_bgr(page)
        tpl = cv2.imread(tpl_path, cv2.IMREAD_COLOR)
        if screen is None or tpl is None:
            return None
        if tpl.shape[0] > screen.shape[0] or tpl.shape[1] > screen.shape[1]:
            return None

        screen_gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(screen_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= threshold:
            h, w = tpl_gray.shape[:2]
            return int(max_loc[0] + w // 2), int(max_loc[1] + h // 2)
        return None

    async def click_template_if_present(self, page: Any, template_name: str) -> bool:
        coords = await self.find_template(page, template_name)
        if coords:
            await page.mouse.click(coords[0], coords[1])
            return True
        return False


async def save_step_shot(page: Any, run_dir: str, label: str) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f"{label}.png")
    try:
        await page.screenshot(path=path, full_page=True)
    except Exception:
        pass
    return path


async def _click_first_visible(scope: Any, selectors: list[str], timeout_ms: int = 3000) -> bool:
    for sel in selectors:
        try:
            loc = scope.locator(sel).first
            if await loc.count() > 0 and await loc.is_visible(timeout=timeout_ms):
                await loc.click(timeout=timeout_ms)
                return True
        except Exception:
            continue
    return False


async def fallback_tap_progress_buttons(page: Any, mapper: AsyncCv2VisualMapper) -> bool:
    fallback_groups = [
        (["button:has-text('Continue')", "div[role='button']:has-text('Continue')"], "continue_btn.png"),
        (["button:has-text('Next')", "div[role='button']:has-text('Next')"], "next_btn.png"),
        (["button:has-text('Get started')", "div[role='button']:has-text('Get started')"], "get_started_btn.png"),
    ]
    for sels, tpl in fallback_groups:
        if await _click_first_visible(page, sels, timeout_ms=2000):
            return True
        if await mapper.click_template_if_present(page, tpl):
            return True
    return False


async def _find_visible_code_input(page: Any) -> Any:
    code_selectors = [
        "input[placeholder='Code']",
        "input[aria-label='Code']",
        "input[name='email_confirmation_code']",
        "input[autocomplete='one-time-code']",
        "input[inputmode='numeric']",
        "input[type='number']",
        "input[type='text']",
    ]
    for sel in code_selectors:
        try:
            loc = page.locator(sel).first
            if await loc.count() > 0 and await loc.is_visible(timeout=1500):
                placeholder = (await loc.get_attribute("placeholder") or "").lower()
                aria = (await loc.get_attribute("aria-label") or "").lower()
                if "search" in placeholder or "search" in aria:
                    continue
                return loc
        except Exception:
            continue
    return None


async def _detect_challenge_prompt(page: Any) -> str | None:
    try:
        body_txt = await page.locator("body").inner_text(timeout=1200) or ""
        low = body_txt.lower()
        if ("check your email" in low or "enter the code we sent" in low) and await _find_visible_code_input(page) is not None:
            m = re.search(r"enter the code we sent to\s+([^\n]+)", body_txt, re.IGNORECASE)
            return m.group(1).strip() if m else "Email OTP required"
    except Exception:
        pass
    return None


async def _extract_totp_seed_from_page(page: Any) -> str | None:
    blobs: list[str] = []
    try:
        dialogs = page.locator("div[role='dialog']")
        cnt = await dialogs.count()
        for i in range(cnt):
            d = dialogs.nth(i)
            if await d.is_visible():
                txt = (await d.inner_text(timeout=1000) or "").strip()
                if txt:
                    blobs.append(txt)
    except Exception:
        pass

    if not blobs:
        try:
            body_txt = (await page.locator("body").inner_text(timeout=1200) or "").strip()
            if body_txt:
                blobs.append(body_txt)
        except Exception:
            pass

    for blob in blobs:
        for m in re.finditer(r"\b([A-Z2-7]{4}(?:\s+[A-Z2-7]{4}){3,7})\b", blob.upper()):
            candidate = normalize_seed(m.group(1))
            if is_valid_totp_seed(candidate):
                return candidate

        for line in blob.splitlines():
            clean_line = re.sub(r"\s+", "", line.strip().upper())
            if is_valid_totp_seed(clean_line):
                return clean_line

        for m in re.finditer(r"\b([A-Z2-7]{16}|[A-Z2-7]{32})\b", blob.upper()):
            candidate = m.group(1)
            if is_valid_totp_seed(candidate):
                return candidate

    return None


async def _has_invalid_code_error(page: Any) -> bool:
    try:
        txt = (await page.locator("body").inner_text(timeout=1200) or "").lower()
        return (
            "this code isn't right" in txt
            or "code isn't right" in txt
            or "invalid code" in txt
            or "incorrect code" in txt
        )
    except Exception:
        return False


@dataclass
class PendingChallenge:
    challenge_id: str
    username: str
    run_dir: str
    created_at: float
    pw_instance: Any
    browser: Any
    context: Any
    page: Any
    mapper: AsyncCv2VisualMapper


class AsyncChallengeManager:
    def __init__(self) -> None:
        self._items: dict[str, PendingChallenge] = {}

    async def _cleanup_expired(self) -> None:
        now = time.time()
        expired_ids = [
            cid for cid, item in self._items.items() if (now - item.created_at) > CHALLENGE_TTL_SEC
        ]
        for cid in expired_ids:
            item = self._items.pop(cid)
            await self._close_item(item)

    @staticmethod
    async def _close_item(item: PendingChallenge) -> None:
        for fn in (item.context.close, item.browser.close, item.pw_instance.stop):
            try:
                await fn()
            except Exception:
                pass

    async def store(self, item: PendingChallenge) -> str:
        await self._cleanup_expired()
        self._items[item.challenge_id] = item
        return item.challenge_id

    async def pop(self, challenge_id: str) -> PendingChallenge | None:
        await self._cleanup_expired()
        return self._items.pop(challenge_id, None)


async def _submit_otp_and_finish_totp(
    page: Any,
    context: Any,
    mapper: AsyncCv2VisualMapper,
    clean_user: str,
    run_dir: str,
    otp_code_val: str,
) -> dict[str, Any]:
    code_input = await _find_visible_code_input(page)
    if code_input is None:
        await save_step_shot(page, run_dir, "error_challenge_no_input")
        raise RuntimeError("OTP challenge input field not found on screen.")

    await code_input.click()
    await code_input.fill(otp_code_val.strip())
    await asyncio.sleep(0.8)
    await save_step_shot(page, run_dir, "02b_challenge_otp_filled")

    if not await _click_first_visible(
        page,
        [
            "button:has-text('Continue')",
            "div[role='button']:has-text('Continue')",
            "button:has-text('Next')",
            "div[role='button']:has-text('Next')",
            "button[type='submit']",
        ],
        timeout_ms=3000,
    ):
        await fallback_tap_progress_buttons(page, mapper)
    await asyncio.sleep(3.5)
    await save_step_shot(page, run_dir, "02c_after_challenge_otp")

    if await _has_invalid_code_error(page):
        await save_step_shot(page, run_dir, "error_challenge_otp_invalid")
        raise RuntimeError("Submitted email/security OTP was rejected ('This code isn't right').")

    clicked_auth_app = await _click_first_visible(
        page,
        [
            "div[role='button']:has-text('Authentication app')",
            "span:has-text('Authentication app')",
            "text=Authentication app",
        ],
        timeout_ms=3000,
    )
    if not clicked_auth_app:
        await mapper.click_template_if_present(page, "auth_app_btn.png")
    await asyncio.sleep(1.5)
    await save_step_shot(page, run_dir, "03_after_auth_app")

    clicked_continue_or_next = await _click_first_visible(
        page,
        [
            "button:has-text('Continue')",
            "div[role='button']:has-text('Continue')",
            "button:has-text('Next')",
            "div[role='button']:has-text('Next')",
        ],
        timeout_ms=3000,
    )
    if not clicked_continue_or_next:
        await fallback_tap_progress_buttons(page, mapper)
    await asyncio.sleep(3.5)
    await save_step_shot(page, run_dir, "04_after_continue_or_next")

    seed = await _extract_totp_seed_from_page(page)
    if not seed:
        if await fallback_tap_progress_buttons(page, mapper):
            await asyncio.sleep(3.0)
            await save_step_shot(page, run_dir, "04b_after_fallback_tap")
            seed = await _extract_totp_seed_from_page(page)

    if not seed:
        await save_step_shot(page, run_dir, "05_no_seed_found")
        raise RuntimeError(f"Could not extract TOTP seed after OTP. Inspect '{run_dir}'.")

    uri = totp_uri(clean_user, seed)

    clicked_enter_code = await _click_first_visible(
        page,
        [
            "button:has-text('Enter code')",
            "div[role='button']:has-text('Enter code')",
            "button:has-text('Next')",
            "div[role='button']:has-text('Next')",
            "button:has-text('Continue')",
            "div[role='button']:has-text('Continue')",
        ],
        timeout_ms=3000,
    )
    if not clicked_enter_code:
        await fallback_tap_progress_buttons(page, mapper)
    await asyncio.sleep(2.5)
    await save_step_shot(page, run_dir, "06_before_code_entry")

    totp_input = await _find_visible_code_input(page)
    if totp_input is None:
        await save_step_shot(page, run_dir, "error_no_code_input")
        raise RuntimeError("Could not locate 6-digit TOTP code input field.")

    submitted_code = ""
    for attempt in range(1, 3):
        if totp_seconds_left() < 3:
            await asyncio.sleep(totp_seconds_left() + 1)

        submitted_code = totp_code(seed)
        await totp_input.click()
        await totp_input.fill("")
        await totp_input.fill(submitted_code)
        await asyncio.sleep(0.8)
        await save_step_shot(page, run_dir, f"06b_code_filled_{attempt}")

        if not await _click_first_visible(
            page,
            [
                "button:has-text('Next')",
                "div[role='button']:has-text('Next')",
                "button:has-text('Continue')",
                "div[role='button']:has-text('Continue')",
            ],
            timeout_ms=3000,
        ):
            await fallback_tap_progress_buttons(page, mapper)
        await asyncio.sleep(3.0)

        if not await _has_invalid_code_error(page):
            break

        await save_step_shot(page, run_dir, f"06c_invalid_code_{attempt}")
        if attempt == 2:
            raise RuntimeError(f"Rejected TOTP code '{submitted_code}' for seed '{seed}'.")

    await _click_first_visible(
        page,
        ["button:has-text('Done')", "div[role='button']:has-text('Done')"],
        timeout_ms=2500,
    )
    await asyncio.sleep(2.0)
    await save_step_shot(page, run_dir, "07_after_submit")

    updated_cookies = await context.cookies()
    cookie_str = "; ".join(f"{c['name']}={c['value']}" for c in updated_cookies)
    log_info(f"@{clean_user}: 2FA enabled successfully (key={seed})")

    return {
        "status": "enabled",
        "two_factor_enabled": True,
        "username": clean_user,
        "totp_key": seed,
        "totp_uri": uri,
        "verification_code": submitted_code,
        "screenshots_dir": run_dir,
        "cookie": cookie_str,
    }


async def start_or_complete_2fa(
    username: str,
    sessionid: str,
    challenge_manager: AsyncChallengeManager,
    otp: str = "",
    challenge_id: str = "",
    proxy_raw: str = "",
    headless: bool = True,
) -> dict[str, Any]:
    if challenge_id and otp:
        pending = await challenge_manager.pop(challenge_id)
        if pending is None:
            raise ValueError(f"Challenge '{challenge_id}' not found or expired.")
        try:
            return await _submit_otp_and_finish_totp(
                page=pending.page,
                context=pending.context,
                mapper=pending.mapper,
                clean_user=pending.username,
                run_dir=pending.run_dir,
                otp_code_val=otp,
            )
        finally:
            await AsyncChallengeManager._close_item(pending)

    clean_user = username.lstrip("@").strip()
    if not clean_user:
        raise ValueError("username is required.")

    pw_cookies = parse_cookies_for_playwright(sessionid)
    if not any(c["name"] == "sessionid" for c in pw_cookies):
        raise ValueError("sessionid is required.")

    proxy_cfg = parse_proxy_for_playwright(proxy_raw)
    mapper = AsyncCv2VisualMapper()
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(SCREENSHOT_DIR, f"{clean_user}_{run_stamp}")

    pw_inst = await async_playwright().start()
    launch_args: dict[str, Any] = {"headless": headless}
    if proxy_cfg:
        launch_args["proxy"] = proxy_cfg

    browser = await pw_inst.chromium.launch(**launch_args)
    context = await browser.new_context(viewport={"width": 1280, "height": 800})
    await context.add_cookies(pw_cookies)
    page = await context.new_page()

    keep_open = False
    try:
        log_info(f"@{clean_user}: opening Accounts Center 2FA page...")
        await page.goto(AC_TWO_FACTOR_URL, wait_until="domcontentloaded", timeout=35000)
        await asyncio.sleep(3.5)
        await save_step_shot(page, run_dir, "01_page_loaded")

        if "/accounts/login" in page.url or "login.php" in page.url:
            await save_step_shot(page, run_dir, "error_login_redirect")
            raise RuntimeError(f"Redirected to login ({page.url}).")

        if not await _click_first_visible(
            page,
            ["button:has-text('Get started')", "div[role='button']:has-text('Get started')"],
            timeout_ms=3000,
        ):
            await fallback_tap_progress_buttons(page, mapper)
        await asyncio.sleep(2.5)
        await save_step_shot(page, run_dir, "02_after_get_started")

        challenge_target = await _detect_challenge_prompt(page)
        if challenge_target is not None:
            if otp:
                return await _submit_otp_and_finish_totp(
                    page=page,
                    context=context,
                    mapper=mapper,
                    clean_user=clean_user,
                    run_dir=run_dir,
                    otp_code_val=otp,
                )
            cid = f"chal_{secrets.token_hex(6)}"
            keep_open = True
            await challenge_manager.store(
                PendingChallenge(
                    challenge_id=cid,
                    username=clean_user,
                    run_dir=run_dir,
                    created_at=time.time(),
                    pw_instance=pw_inst,
                    browser=browser,
                    context=context,
                    page=page,
                    mapper=mapper,
                )
            )
            log_info(f"@{clean_user}: challenge required ({cid}) -> {challenge_target}")
            return {
                "status": "challenge_required",
                "two_factor_enabled": False,
                "username": clean_user,
                "totp_key": None,
                "challenge_id": cid,
                "challenge_type": "email_otp",
                "challenge_target": challenge_target,
                "next_step": "POST /2fa/verify with {'challenge_id': '<cid>', 'otp': '<6_or_8_digit_code>'}",
                "screenshots_dir": run_dir,
            }

        clicked_auth_app = await _click_first_visible(
            page,
            [
                "div[role='button']:has-text('Authentication app')",
                "span:has-text('Authentication app')",
                "text=Authentication app",
            ],
            timeout_ms=3000,
        )
        if not clicked_auth_app:
            await mapper.click_template_if_present(page, "auth_app_btn.png")
        await asyncio.sleep(1.5)
        await save_step_shot(page, run_dir, "03_after_auth_app")

        clicked_continue_or_next = await _click_first_visible(
            page,
            [
                "button:has-text('Continue')",
                "div[role='button']:has-text('Continue')",
                "button:has-text('Next')",
                "div[role='button']:has-text('Next')",
            ],
            timeout_ms=3000,
        )
        if not clicked_continue_or_next:
            await fallback_tap_progress_buttons(page, mapper)
        await asyncio.sleep(3.5)
        await save_step_shot(page, run_dir, "04_after_continue_or_next")

        challenge_target = await _detect_challenge_prompt(page)
        if challenge_target is not None:
            if otp:
                return await _submit_otp_and_finish_totp(
                    page=page,
                    context=context,
                    mapper=mapper,
                    clean_user=clean_user,
                    run_dir=run_dir,
                    otp_code_val=otp,
                )
            cid = f"chal_{secrets.token_hex(6)}"
            keep_open = True
            await challenge_manager.store(
                PendingChallenge(
                    challenge_id=cid,
                    username=clean_user,
                    run_dir=run_dir,
                    created_at=time.time(),
                    pw_instance=pw_inst,
                    browser=browser,
                    context=context,
                    page=page,
                    mapper=mapper,
                )
            )
            log_info(f"@{clean_user}: challenge required after Continue ({cid}) -> {challenge_target}")
            return {
                "status": "challenge_required",
                "two_factor_enabled": False,
                "username": clean_user,
                "totp_key": None,
                "challenge_id": cid,
                "challenge_type": "email_otp",
                "challenge_target": challenge_target,
                "next_step": "POST /2fa/verify with {'challenge_id': '<cid>', 'otp': '<6_or_8_digit_code>'}",
                "screenshots_dir": run_dir,
            }

        seed = await _extract_totp_seed_from_page(page)
        if not seed:
            if await fallback_tap_progress_buttons(page, mapper):
                await asyncio.sleep(3.0)
                await save_step_shot(page, run_dir, "04b_after_fallback_tap")
                seed = await _extract_totp_seed_from_page(page)

        if not seed:
            await save_step_shot(page, run_dir, "05_no_seed_found")
            raise RuntimeError(f"Could not extract TOTP seed. URL={page.url} dir={run_dir}")

        uri = totp_uri(clean_user, seed)

        clicked_enter_code = await _click_first_visible(
            page,
            [
                "button:has-text('Enter code')",
                "div[role='button']:has-text('Enter code')",
                "button:has-text('Next')",
                "div[role='button']:has-text('Next')",
                "button:has-text('Continue')",
                "div[role='button']:has-text('Continue')",
            ],
            timeout_ms=3000,
        )
        if not clicked_enter_code:
            await fallback_tap_progress_buttons(page, mapper)
        await asyncio.sleep(2.5)
        await save_step_shot(page, run_dir, "06_before_code_entry")

        totp_input = await _find_visible_code_input(page)
        if totp_input is None:
            await save_step_shot(page, run_dir, "error_no_code_input")
            raise RuntimeError("Could not locate 6-digit TOTP code input field.")

        submitted_code = ""
        for attempt in range(1, 3):
            if totp_seconds_left() < 3:
                await asyncio.sleep(totp_seconds_left() + 1)

            submitted_code = totp_code(seed)
            await totp_input.click()
            await totp_input.fill("")
            await totp_input.fill(submitted_code)
            await asyncio.sleep(0.8)
            await save_step_shot(page, run_dir, f"06b_code_filled_{attempt}")

            if not await _click_first_visible(
                page,
                [
                    "button:has-text('Next')",
                    "div[role='button']:has-text('Next')",
                    "button:has-text('Continue')",
                    "div[role='button']:has-text('Continue')",
                ],
                timeout_ms=3000,
            ):
                await fallback_tap_progress_buttons(page, mapper)
            await asyncio.sleep(3.0)

            if not await _has_invalid_code_error(page):
                break

            await save_step_shot(page, run_dir, f"06c_invalid_code_{attempt}")
            if attempt == 2:
                raise RuntimeError(f"Rejected TOTP code '{submitted_code}' for seed '{seed}'.")

        await _click_first_visible(
            page,
            ["button:has-text('Done')", "div[role='button']:has-text('Done')"],
            timeout_ms=2500,
        )
        await asyncio.sleep(2.0)
        await save_step_shot(page, run_dir, "07_after_submit")

        updated_cookies = await context.cookies()
        cookie_str = "; ".join(f"{c['name']}={c['value']}" for c in updated_cookies)
        log_info(f"@{clean_user}: 2FA enabled successfully (key={seed})")

        return {
            "status": "enabled",
            "two_factor_enabled": True,
            "username": clean_user,
            "totp_key": seed,
            "totp_uri": uri,
            "verification_code": submitted_code,
            "screenshots_dir": run_dir,
            "cookie": cookie_str,
        }
    finally:
        if not keep_open:
            for fn in (context.close, browser.close, pw_inst.stop):
                try:
                    await fn()
                except Exception:
                    pass


def create_app() -> web.Application:
    if web is None:
        raise RuntimeError("aiohttp is not installed. Run: pip install aiohttp")

    app = web.Application()
    run_lock = asyncio.Lock()
    challenges = AsyncChallengeManager()

    async def read_params(request: web.Request) -> dict[str, str]:
        out: dict[str, str] = {k: unquote(v).strip() for k, v in request.query.items()}
        for k, v in request.match_info.items():
            out[k] = unquote(v).strip()

        if request.can_read_body:
            try:
                if request.content_type == "application/json":
                    body = await request.json()
                    if isinstance(body, dict):
                        for k, v in body.items():
                            if v is not None:
                                out[str(k)] = str(v).strip()
                else:
                    post = await request.post()
                    for k, v in post.items():
                        if v is not None:
                            out[str(k)] = str(v).strip()
            except Exception as exc:
                log_err(f"Request body parse warning: {exc}")
        return out

    async def handle_2fa(request: web.Request) -> web.Response:
        p = await read_params(request)
        username = p.get("username") or p.get("user") or ""
        sessionid = p.get("sessionid") or p.get("session_id") or p.get("cookie") or ""
        otp = p.get("otp") or p.get("code") or ""
        challenge_id = p.get("challenge_id") or ""
        proxy = p.get("proxy") or ""
        headless = (p.get("headless") or "true").lower() in ("1", "true", "yes", "y")

        if not challenge_id and (not username or not sessionid):
            log_err("400 Bad Request on /2fa: missing username or sessionid")
            return web.json_response(
                {
                    "ok": False,
                    "two_factor_enabled": False,
                    "error": "Both 'username' and 'sessionid' are required.",
                    "timestamp": utc_now_iso(),
                },
                status=400,
            )

        async with run_lock:
            try:
                res = await start_or_complete_2fa(
                    username=username,
                    sessionid=sessionid,
                    challenge_manager=challenges,
                    otp=otp,
                    challenge_id=challenge_id,
                    proxy_raw=proxy,
                    headless=headless,
                )
                return web.json_response({"ok": True, "timestamp": utc_now_iso(), **res}, status=200)
            except Exception as exc:
                log_err(f"500 on /2fa for @{username.lstrip('@')}: {exc}", exc=exc, show_tb=True)
                return web.json_response(
                    {
                        "ok": False,
                        "two_factor_enabled": False,
                        "username": username.lstrip("@").strip(),
                        "totp_key": None,
                        "error": str(exc),
                        "timestamp": utc_now_iso(),
                    },
                    status=500,
                )

    async def handle_verify(request: web.Request) -> web.Response:
        p = await read_params(request)
        challenge_id = p.get("challenge_id") or ""
        otp = p.get("otp") or p.get("code") or ""
        if not challenge_id or not otp:
            log_err("400 Bad Request on /2fa/verify: missing challenge_id or otp")
            return web.json_response(
                {
                    "ok": False,
                    "two_factor_enabled": False,
                    "error": "Both 'challenge_id' and 'otp' are required for /2fa/verify.",
                    "timestamp": utc_now_iso(),
                },
                status=400,
            )

        async with run_lock:
            try:
                res = await start_or_complete_2fa(
                    username="",
                    sessionid="",
                    challenge_manager=challenges,
                    otp=otp,
                    challenge_id=challenge_id,
                    proxy_raw="",
                    headless=True,
                )
                return web.json_response({"ok": True, "timestamp": utc_now_iso(), **res}, status=200)
            except Exception as exc:
                log_err(f"500 on /2fa/verify ({challenge_id}): {exc}", exc=exc, show_tb=True)
                return web.json_response(
                    {
                        "ok": False,
                        "two_factor_enabled": False,
                        "totp_key": None,
                        "error": str(exc),
                        "timestamp": utc_now_iso(),
                    },
                    status=500,
                )

    app.router.add_get("/2fa", handle_2fa)
    app.router.add_post("/2fa", handle_2fa)
    app.router.add_post("/2fa/verify", handle_verify)
    app.router.add_get("/2fa/verify", handle_verify)
    return app


def main() -> None:
    app = create_app()
    print(f"[API] Listening on http://{API_HOST}:{API_PORT} (/2fa & /2fa/verify)", flush=True)
    web.run_app(app, host=API_HOST, port=API_PORT)


if __name__ == "__main__":
    main()
