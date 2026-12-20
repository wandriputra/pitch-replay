# Menu home & live session semi-live — desain

Tanggal: 2026-12-17 · Status: draf, menunggu persetujuan

## Maksud dan alasan

Tim analis ingin memakai pitch-replay **tanpa CLI**: memilih video atau klip,
mengkalibrasi, mengekstrak, menonton replay dan melihat statistik dari satu
aplikasi. Mereka juga ingin analitik dari **siaran live**. Real-time tidak
mungkin dengan pipeline saat ini (kalibrasi manual yang melihat ke depan,
tahap-tahap yang butuh seluruh klip, input harus file yang bisa di-seek),
jadi targetnya **semi-live**: layar direkam per potongan, tiap potongan
dikalibrasi dan diekstrak sementara perekaman berjalan, hasil tersedia dengan
jeda **≤ ~15 menit** dari siaran.

Penggunaan: satu laptop Mac, satu operator yang mengkalibrasi, analis ikut
menonton di layar yang sama. Ekspor/berbagi hasil **belum** dibutuhkan.

## Tujuan

1. Perintah `pitch-replay` tanpa argumen (atau `pitch-replay home`) membuka
   menu home di jendela pygame.
2. Dari menu: buka video (drag & drop ke jendela, atau daftar video dari
   folder), kalibrasi, extract dengan progres terlihat, lihat replay, lihat
   statistik.
3. Daftar klip tracking yang sudah ada (folder berisi `match.json` di bawah
   `build/`), bisa langsung dibuka di viewer atau layar statistik.
4. **Live session**: pilih area layar yang berisi video siaran, mulai rekam;
   rekaman otomatis dipotong per N menit (default 5); tiap potongan masuk
   antrian dengan status yang terlihat; operator mengkalibrasi potongan yang
   menunggu sementara rekaman dan extract potongan lain tetap berjalan.
5. Statistik per potongan dan **statistik gabungan tingkat tim** sejak awal
   sesi.
6. Sesi tersimpan di disk dan bisa dilanjutkan setelah aplikasi ditutup.

## Bukan tujuan

- Analitik real-time atau input stream langsung.
- Ekspor/berbagi (MP4, CSV, kirim ke orang lain). CLI `render` tetap ada.
- Kalibrasi otomatis lapangan (tidak ada bobot model yang dibundel).
- Identitas pemain lintas potongan; statistik gabungan per pemain.
- Perekaman layar di Windows/Linux (perekaman hanya macOS; menu tetap jalan di
  mana saja, tombol live session dinonaktifkan dengan pesan jelas).
- Menggantikan CLI. Semua perintah CLI tetap ada dan tidak berubah perilakunya.

## Anti-tujuan (gagal walaupun "jalan")

- Menu membeku saat extract berjalan (model berjalan berat di MPS/CPU).
- Rekaman hilang/terputus karena operator sedang mengkalibrasi atau karena
  aplikasi crash: file potongan yang sudah selesai harus tetap utuh di disk.
- Statistik gabungan yang diam-diam menukar home/away antar potongan.
- Dependensi Python baru berlisensi GPL/AGPL (aturan lisensi repo).

## Batasan

- Python 3.11+, macOS Apple Silicon sebagai target utama; pygame-ce sudah ada.
- FFmpeg dari `imageio-ffmpeg` (sudah terpasang) mendukung input
  `avfoundation` dan encoder `libx264` serta `h264_videotoolbox` —
  terverifikasi di mesin ini. Tidak perlu dependensi baru untuk merekam.
- macOS mewajibkan izin *Screen Recording* untuk aplikasi terminal/Python yang
  menjalankan FFmpeg; kegagalan izin harus muncul sebagai pesan yang jelas.
- `pygame.display` hanya satu jendela per proses. `run_viewer` dan
  `_run_calibrate` masing-masing memanggil `pygame.display.init()` dan
  `quit()`; menu harus bisa menyerahkan jendela ke layar itu lalu
  menginisialisasi ulang setelahnya.
- Kalibrasi butuh fps video = fps kalibrasi; rekaman harus **fps konstan**.
- Extract memuat torch/RF-DETR; dependensi extract opsional (`.[extract]`).
  Tanpa itu, menu tetap jalan untuk melihat klip; tombol yang butuh extract
  menampilkan cara install.
- Jeda target ≤ 15 menit: potongan 5 menit + kalibrasi beberapa menit +
  extract beberapa menit di MPS.

## Pendekatan yang dipertimbangkan

**A. Menu pygame dalam satu aplikasi (dipilih).** Menu digambar dengan pygame
seperti viewer dan kalibrasi yang sudah ada; tombol berpindah ke layar yang
sudah ada lalu kembali. Perekaman lewat FFmpeg bawaan, extract di proses
terpisah. Tanpa dependensi baru, satu gaya visual, cocok untuk satu layar
bersama. Kekurangan: widget (tombol, daftar) digambar sendiri; tidak ada
dialog file bawaan — diganti drag & drop dan daftar folder.

**B. Menu web lokal.** UI lebih kaya, sejalan dengan "web viewer" di roadmap,
tetapi viewer/kalibrasi tetap jendela pygame terpisah (bolak-balik
browser↔jendela) dan menambah dependensi web.

**C. Tkinter/Qt.** Dialog file native, tetapi di macOS Tkinter dan pygame sama-
sama butuh main thread (rawan konflik), dan Qt terlalu berat untuk sebuah menu.

Pengguna memilih **A**.

## Desain

### Layar dan alur

Satu loop pygame "aplikasi" dengan layar-layar:

- **Home**: tombol *Buka video*, *Mulai live session*, *Lanjutkan sesi*;
  daftar klip tersimpan; daftar video di folder video; area drop.
- **Video**: untuk satu video yang dibuka — status kalibrasi, tombol
  *Kalibrasi*, *Extract* (dengan bar progres), *Lihat*, *Statistik*.
- **Live session**: indikator REC + durasi, tombol *Stop*, daftar potongan
  dengan status dan tombol per potongan, ringkasan statistik gabungan.
- **Pilih area**: screenshot layar penuh, operator menyeret persegi di atas
  area video siaran.
- **Statistik**: tabel ringkas dari `stats.summary()` (per klip) atau agregat
  gabungan.
- **Viewer** dan **Kalibrasi**: memanggil `run_viewer` / `_run_calibrate`
  yang sudah ada; menu kembali saat jendela itu ditutup (Esc).

Sketsa live session:

```
┌─ pitch-replay ── Live: 2026-12-17 19:30 ─────────────┐
│  ● REC 13:12      [ Stop ]                           │
│                                                      │
│  #1 00:00–05:00  ✓ siap            [Lihat][Stats]    │
│  #2 05:00–10:00  ⏳ extract 42%                      │
│  #3 10:00–15:00  ⚠ perlu kalibrasi [Kalibrasi]       │
│  #4 15:00–…      ● merekam                           │
│                                                      │
│  Gabungan (#1): possession 54–46 · width 41/38 m ... │
└──────────────────────────────────────────────────────┘
```

### Status potongan

`merekam → perlu kalibrasi → menunggu extract → extract (n%) → siap`, plus
`gagal` dengan pesan dan tombol *Coba lagi*. Kalibrasi dianggap lengkap bila
setiap keyframe di file kalibrasi terkonfirmasi dan fit-nya lolos validasi
yang sama dengan yang dipakai extract; jika tidak, potongan tetap
`perlu kalibrasi` dan menu menampilkan alasan (mis. nomor keyframe yang
ditolak).

### Perekaman

- Proses FFmpeg (`imageio_ffmpeg.get_ffmpeg_exe()`) dengan input
  `avfoundation` layar terpilih, filter `crop` sesuai area, output fps konstan
  25, encoder `h264_videotoolbox` (fallback `libx264 -preset veryfast`),
  muxer `segment` dengan durasi potongan N menit dan keyframe dipaksa di batas
  potongan, tanpa audio.
- Potongan dianggap selesai bila FFmpeg sudah membuka file berikutnya (atau
  proses berhenti dengan rapi); potongan terakhir difinalisasi saat *Stop*
  (kirim `q` ke stdin FFmpeg, bukan kill).
- Pilih area: ambil satu frame layar penuh lewat FFmpeg yang sama, tampilkan
  diperkecil, operator menyeret persegi; koordinat dikonversi ke piksel layar
  (perhatikan skala Retina).
- Jika FFmpeg gagal mulai (izin Screen Recording ditolak, perangkat tidak
  ada), tampilkan pesan yang menyebut cara memberi izin di System Settings.

### Kalibrasi per potongan

Memanggil UI kalibrasi yang ada pada file potongan. Karena rekaman kontinu,
keyframe pertama potongan N dipra-isi dari titik keyframe terakhir potongan
N−1 sebagai titik **belum terkonfirmasi** (biru), lewat mekanisme pra-isi yang
sudah ada; operator tetap harus mengonfirmasi. Interval keyframe default 4 s
seperti CLI.

### Extract di latar belakang

- Satu worker, satu potongan pada satu waktu, urut FIFO.
- Dijalankan sebagai **subprocess** `python -m pitch_replay.cli extract ...`
  (bukan thread) agar GIL/torch tidak membekukan menu dan crash model tidak
  menjatuhkan aplikasi. Progres dibaca dari stdout (`stage: i/n`, format yang
  sudah dicetak CLI).
- Opsi extract memakai default CLI (`--device auto`, RF-DETR nano 768).

### Penyimpanan sesi

```
build/live/2026-12-17_1930/
  session.json          # area layar, durasi potongan, fps, status potongan
  chunk_001.mp4
  chunk_001/calibration.json
  chunk_001/tracking/   # match.json, frames.parquet, boxes.parquet, ...
  ...
```

`session.json` ditulis ulang secara atomik (tulis file sementara lalu
rename). Saat sesi dibuka kembali, status diturunkan ulang dari isi disk
(ada tracking lengkap → siap; ada kalibrasi lengkap → menunggu extract; dst.),
dan extract yang terputus diantrikan ulang.

### Statistik gabungan

Hanya **tingkat tim**: possession, rerata shape (width/length/area), tinggi
garis pertahanan, space share, jumlah sprint tim — digabung dari `summary()`
tiap potongan, berbobot jumlah frame terukur masing-masing ukuran
(`frames_measured`, `line_frames`, `space_frames`, frame possession).

Home/away tiap potongan ditentukan extract dari posisi, bukan klub, jadi bisa
tertukar antar potongan. Penyelarasan: tim di potongan N dicocokkan ke tim
potongan #1 berdasarkan jarak warna kit (CIELAB) yang tersimpan di metadata;
bila tidak jelas (selisih warna kedua pasangan terlalu dekat), potongan itu
ditandai dan **tidak** dimasukkan ke gabungan, dengan keterangan di layar.
Statistik per pemain tidak digabung (tidak ada identitas lintas potongan).

### Membuka video tanpa CLI

- Drag & drop file video ke jendela menu (`pygame.DROPFILE`).
- Daftar video dari folder `videos/` di root repo (diabaikan git), dibuat jika
  belum ada.
- Output video yang dibuka disimpan di `build/videos/<nama-video>/`
  (`calibration.json`, `tracking/`), sehingga membuka video yang sama lagi
  melanjutkan pekerjaan sebelumnya.

### Titik masuk

`pitch-replay` tanpa subcommand dan `pitch-replay home` membuka menu. Perilaku
subcommand lain tidak berubah.

### Pengujian

- Logika (state potongan, turunan status dari disk, penyusun perintah FFmpeg,
  parser progres, agregasi dan penyelarasan tim) dipisah dari kode gambar dan
  diuji unit.
- Antrian extract diuji dengan subprocess palsu.
- Smoke test menu dengan `SDL_VIDEODRIVER=dummy`, seperti viewer.
- Perekaman nyata (`avfoundation`) tidak diuji otomatis; uji manual
  terdokumentasi.

## Hasil review pembangun (diputuskan Claude, pengguna minta lanjut)

- **Layar.** avfoundation merekam apa pun yang tampil di layar. Jika ada ≥2
  layar, operator memilih layar yang direkam, dan menu/viewer/kalibrasi dibuka
  di layar lain (`set_mode(..., display=i)`; `run_viewer` dan `_run_calibrate`
  mendapat parameter opsional `display`). Jika hanya satu layar, menu
  menampilkan peringatan bahwa jendela aplikasi yang menutupi area siaran ikut
  terekam. Pemetaan "Capture screen M" ke indeks display pygame M adalah
  heuristik.
- **Beban kalibrasi.** Interval keyframe live default **6 s** (batas extract
  8 s), dapat diubah per sesi. Ada status **Lewati** (`skipped`) untuk
  potongan tanpa pertandingan (pra-laga, jeda, iklan); potongan yang dilewati
  tidak masuk gabungan. Replay di dalam potongan: operator menghapus
  keyframe di bagian replay (bagian itu jadi tidak terpakai).
- **Antrian** tetap FIFO, satu extract pada satu waktu, berjalan di thread
  latar sendiri, jadi tetap maju saat jendela kalibrasi/viewer (loop blocking)
  terbuka. Waktu extract nyata diukur pada uji akhir dan dilaporkan.
- **Progres** hanya per tahap (nama tahap yang sedang berjalan + waktu
  berjalan), bukan persentase; pipeline tidak diubah.
- **Pra-isi** potongan berikutnya: kode baru membangun grid keyframe lengkap
  dan mengisi keyframe 0 dengan titik keyframe terakhir potongan sebelumnya
  sebagai belum terkonfirmasi.
- **Referensi tim gabungan** = potongan siap pertama yang warnanya bukan warna
  fallback (`#E63946`/`#2A6FDB`); potongan dengan warna fallback tidak masuk
  gabungan. Tim ditampilkan dengan swatch warna kit, bukan nama klub.
- **Lanjutkan sesi** = menyelesaikan kalibrasi/extract potongan yang sudah
  tersimpan; tidak melanjutkan rekaman ke sesi yang sama. Rekaman tidak dijamin
  berlanjut bila aplikasi crash; file potongan yang selesai tetap utuh.
- **Statistik gabungan** memakai `possession()` dan `sprints()` langsung
  (frame count dan jumlah per peran), bukan hanya `summary()`.
- Setelah viewer/kalibrasi kembali, menu menginisialisasi ulang display **dan
  font**.

## Diserahkan ke pembangun

- Tata letak modul (mis. `src/pitch_replay/app/`), gaya visual widget, font.
- Detail parameter FFmpeg yang tepat, selama hasilnya fps konstan dan potongan
  terfinalisasi dengan benar.
- Ambang angka untuk penyelarasan warna tim.
- Cara menampilkan pesan error dan konfirmasi di dalam pygame.

## Keputusan yang diambil Claude (bukan diputuskan pengguna)

- Panjang potongan default 5 menit (dapat diubah per sesi).
- Extract sebagai subprocess CLI, satu per satu.
- Pra-isi kalibrasi dari potongan sebelumnya.
- Statistik gabungan hanya tingkat tim, dengan penyelarasan warna kit.
- Lokasi `videos/` dan `build/live/`, `build/videos/`.
- Perekaman khusus macOS.
