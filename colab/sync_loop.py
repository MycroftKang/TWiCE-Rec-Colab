"""VM 로컬 체크포인트 → 드라이브 검증 동기화 루프 (15분 주기).

검증: 복사 후 파일 수·총 바이트를 드라이브 쪽에서 다시 읽어 비교. 성공 시에만
이전 드라이브 체크포인트를 정리한다. 결과는 /content/sync.log에 기록."""

import os, re, shutil, time

DRIVE = "/content/drive/MyDrive/Dev/TWiCE-Rec/sft_c0_v3"
LOCAL = "/content/ckpts_c0_v3"
LOG = "/content/sync.log"


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def dir_stat(d):
    files = []
    for root, _, fs in os.walk(d):
        for x in fs:
            p = os.path.join(root, x)
            files.append((os.path.relpath(p, d), os.path.getsize(p)))
    return sorted(files)


def newest_ckpt():
    if not os.path.isdir(LOCAL):
        return None
    cks = [d for d in os.listdir(LOCAL) if re.match(r"checkpoint-\d+$", d)]
    return max(cks, key=lambda d: int(d.split("-")[1])) if cks else None


def settled(d, wait=5):
    """트레이너가 쓰는 중인 디렉터리 배제: 지표 파일 존재 + 5초 간격 스캔 불변."""
    if not os.path.exists(os.path.join(d, "trainer_state.json")):
        return False
    s1 = dir_stat(d)
    time.sleep(wait)
    return s1 == dir_stat(d)


last_synced = None
log("sync loop start (settled-check v2)")
while True:
    try:
        ck = newest_ckpt()
        if ck and ck != last_synced and settled(f"{LOCAL}/{ck}"):
            src, dst = f"{LOCAL}/{ck}", f"{DRIVE}/{ck}"
            tmp = dst + ".syncing"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            os.rename(tmp, dst)
            if dir_stat(src) == dir_stat(dst):
                log(f"SYNCED {ck}")
                # 검증 성공 시에만 드라이브의 옛 체크포인트 정리 (최신 1개 유지)
                for old in os.listdir(DRIVE):
                    if re.match(r"checkpoint-\d+$", old) and old != ck:
                        shutil.rmtree(f"{DRIVE}/{old}", ignore_errors=True)
                last_synced = ck
            else:
                log(f"SYNC_FAIL verify mismatch {ck}")
        # 학습 종료 산출물(병합 모델)도 동기화
        lora_src = LOCAL + "_lora" if os.path.isdir(LOCAL + "_lora") else None
        merged_marker = f"{DRIVE}/../sft_c0_v3_lora/.synced"
        if lora_src and not os.path.exists(merged_marker):
            dstl = os.path.abspath(f"{DRIVE}/../sft_c0_v3_lora")
            shutil.rmtree(dstl, ignore_errors=True)
            shutil.copytree(lora_src, dstl)
            if dir_stat(lora_src) == dir_stat(dstl):
                open(merged_marker, "w").write("ok")
                log("SYNCED merged _lora dir")
            else:
                log("SYNC_FAIL merged _lora verify mismatch")
        for lf in ("/content/sft_full.log", "/content/sync.log"):
            if os.path.exists(lf):
                shutil.copy(lf, f"{DRIVE}/{os.path.basename(lf)}")
    except Exception as e:
        log(f"SYNC_FAIL {type(e).__name__}: {str(e)[:150]}")
    time.sleep(900)
