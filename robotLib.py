import urllib.request
import time 
# import requests

urlSpeed2 = "http://192.168.4.1/?State=2"
urlSpeed4 = "http://192.168.4.1/?State=4"
urlMaju = "http://192.168.4.1/?State=F"
urlMundur = "http://192.168.4.1/?State=B"
urlStop = "http://192.168.4.1/?State=S"
urlBelokKiri = "http://192.168.4.1/?State=L"
urlBelokKanan = "http://192.168.4.1/?State=R"


def _buka_url(url: str, timeout: float = 0.6) -> None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            _ = response
    except urllib.error.URLError as e:
        print(f"[WARN] Gagal mengirim ke {url}: {e.reason}")


def stop(durasi=0.001):
    print('Stop')
    _buka_url(urlStop)
    time.sleep(durasi)  # konversi ke detik


def setSpeed(speed=2):
    urlSpeed = "http://192.168.4.1/?State=%i" % speed
    print('Set speed: ', speed)
    _buka_url(urlSpeed)
    time.sleep(0.001)  # konversi ke detik


def maju(durasi=0.1):
    print('Mulai maju')
    _buka_url(urlMaju)
    time.sleep(durasi)  # konversi ke detik


def maju3cm():
    setSpeed(1)
    print('Mulai maju')
    _buka_url(urlMaju)
    time.sleep(0.05)  # konversi ke detik
    stop()


def mundur(durasi=0.1):
    print('Mulai mundur')
    _buka_url(urlMundur)
    time.sleep(durasi)  # konversi ke detik


def mundur3cm():
    setSpeed(1)
    print('Mulai mundur')
    _buka_url(urlMundur)
    time.sleep(0.05)  # konversi ke detik
    stop()


def beloKanan(durasi=0.05):
    print('Belok kanan')
    _buka_url(urlBelokKanan)
    time.sleep(durasi)  # konversi ke detik


def belokKanan10Derajat():
    setSpeed(1)
    print('Belok kanan 10 derajat')
    _buka_url(urlBelokKanan)
    time.sleep(0.05)  # konversi ke detik
    stop()


def beloKiri(durasi=0.02):
    print('Belok kiri')
    _buka_url(urlBelokKiri)
    time.sleep(durasi)  # konversi ke detik


def belokKiri10Derajat():
    setSpeed(1)
    print('Belok kiri')
    _buka_url(urlBelokKiri)
    time.sleep(0.05)  # konversi ke detik
    stop()


if __name__ == "__main__":
    setSpeed(2)
    isRun = True
    try:
        while isRun:
            cmdr = input("Masukkan perintah (maju, mundur, belok_kiri, belok_kanan, stop, keluar): ")
            if cmdr == "q" or cmdr == "keluar":
                isRun = False   
                break
            elif cmdr == "f" or cmdr == "maju":
                maju()
                stop()
            elif cmdr == "b" or cmdr == "mundur":
                mundur()
                stop()
            elif cmdr == "l" or cmdr == "belok_kiri":
                beloKiri()
                stop()
            elif cmdr == "r" or cmdr == "belok_kanan":
                beloKanan()
                stop()
            elif cmdr == "s" or cmdr == "stop":
                stop()
            elif cmdr == "sp" or cmdr == "speed":
                spd = input("Masukkan speed baru: ")
                setSpeed(int(spd)) 
                stop()
            else:
                print("Perintah tidak valid. Silakan coba lagi.")
    except urllib.error.URLError as e:
        print(f"Error: {e.reason}")