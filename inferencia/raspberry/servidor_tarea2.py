"""BMI270 FIFO/TCP v2. Solo biblioteca estandar Python 3.9+.
Captura binaria en hilo propio; web sin dependencias ni acceso al archivo caliente.

[AGREGADO Tarea 2] (todo lo nuevo está marcado con "Tarea 2"):
  * Inferencia en la Raspberry: las muestras que llegan (200 Hz) se pasan a g, se promedian de a 4 (50 Hz)
    y cada 50 muestras nuevas se clasifica la ventana de 100 (2 s) con el modelo elegido -> 1 predicción/s.
    Usa los modelos de ../entrenamiento/salidas_* y las funciones de 04_inferencia_raspberry.py.
  * Inferencia en el ESP32: "START <hz> ESP32"; el ESP32 manda frames tipo 7 (clase, confianza, tiempo).
  * Elegir modelo: "MODELO <nombre>" al ESP32 (frame tipo 8 confirma el modelo activo y la memoria).
Ejecutar desde esta carpeta:  python3 servidor_tarea2.py    y abrir http://127.0.0.1:8080
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import queue
import select
import socket
import struct
import threading
import tempfile
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote

HEADER = struct.Struct('<4sBBHII')
SAMPLE = struct.Struct('<Qhhh')
RATES = (25, 50, 100, 200, 400, 800, 1600)
MAX_PAYLOAD = 1536


class Decoder:
    def __init__(self):
        self.buffer = bytearray()
        self.expected = 0

    def feed(self, data):
        self.buffer.extend(data)
        while len(self.buffer) >= HEADER.size:
            magic, version, kind, size, session, number = HEADER.unpack_from(self.buffer)
            if magic != b'IMU2' or version != 1 or kind not in range(1, 9) or size > MAX_PAYLOAD:   # Tarea 2: 7 y 8
                raise ValueError('Protocolo incompatible. Carga el firmware FIFO/TCP v2.')
            if number != self.expected:
                raise ValueError('Secuencia de bloques invalida: captura interrumpida')
            if len(self.buffer) < HEADER.size + size:
                break
            raw = bytes(self.buffer[:HEADER.size + size])
            del self.buffer[:HEADER.size + size]
            self.expected = (number + 1) & 0xffffffff
            yield kind, session, raw[HEADER.size:], raw


class Recorder:
    def __init__(self, folder, session):
        folder.mkdir(parents=True, exist_ok=True)
        name = f'bmi270_{datetime.now():%Y%m%d_%H%M%S_%f}_{session:08x}'
        self.path = folder / (name + '.partial.imu2')
        self.queue = queue.Queue(maxsize=256)
        self.closing = threading.Event()
        self.error = None
        self.complete = False
        self.thread = threading.Thread(target=self._write, name='disco-binario', daemon=True)
        self.thread.start()

    def append(self, raw):
        if self.error:
            raise OSError('Fallo de disco: ' + str(self.error))
        try:
            self.queue.put(raw, timeout=0.2)
        except queue.Full:
            raise OSError('El disco no drena el buffer: se interrumpe la captura sin ocultar perdidas')

    def _write(self):
        try:
            with self.path.open('xb', buffering=262144) as file:
                last_flush = time.monotonic()
                while not self.closing.is_set() or not self.queue.empty():
                    try:
                        file.write(self.queue.get(timeout=0.1))
                    except queue.Empty:
                        pass
                    if time.monotonic() - last_flush >= 1:
                        file.flush()
                        last_flush = time.monotonic()
                file.flush()
                os.fsync(file.fileno())
            if self.complete:
                final = self.path.with_name(self.path.name.replace('.partial.imu2', '.imu2'))
                self.path.replace(final)
                self.path = final
        except Exception as error:
            self.error = error

    def finish(self, complete=False):
        self.complete = complete
        self.closing.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise OSError('Disco sin responder: el cierre sigue pendiente')
        if self.error:
            raise OSError('Fallo de guardado: ' + str(self.error))


# ============================ [AGREGADO Tarea 2] INFERENCIA EN RASPBERRY ============================
ETIQUETAS = ('caminar', 'trotar', 'correr', 'saltar', 'quieto')   # RF2: etiquetas de la GUI
MODELOS_T2 = ['NB', 'RF', 'SVM', 'CNN', 'LSTM', 'STACKING']   # los 6 del enunciado
# "Quieto" digital (sin muestras): desviación de |a| en la ventana < 0,03 g -> quieto, sin ejecutar el modelo.
# En el dataset la ventana más tranquila de caminar tiene 0,043 g (solo 3 de 1161 ventanas quedan bajo 0,03 g,
# pausas dentro de "saltar"). Igual que UMBRAL_QUIETO_G en el firmware. 0 = desactivado.
UMBRAL_QUIETO_G = 0.03


class InferenciaRaspi:
    """Recibe muestras crudas (int16, ±8 g), decima a 50 Hz como en el dataset y predice 1 vez por segundo
    en un hilo aparte (la recepción TCP nunca espera al modelo)."""
    def __init__(self, app):
        self.app, self.modelos, self.listo = app, {}, False
        self.cola = queue.Queue(maxsize=2)
        self.reiniciar(200)
        threading.Thread(target=self._cargar_y_trabajar, name='inferencia-raspi', daemon=True).start()

    def reiniciar(self, hz):
        self.decim = max(1, hz // 50)
        self.acum, self.n_acum, self.nuevas = [0.0, 0.0, 0.0], 0, 0
        self.ventana = []

    def _cargar_y_trabajar(self):
        import importlib.util
        import numpy as np
        self.np = np
        try:
            ruta = Path(__file__).with_name('04_inferencia_raspberry.py')
            spec = importlib.util.spec_from_file_location('inf04', ruta)
            self.inf04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.inf04)
            self.modelos = self.inf04.cargar_modelos(['clasico', 'cnn', 'lstm', 'stacking'], True)
            self.listo = True
            self.app.update(modelos_raspi=[m for m in MODELOS_T2 if m in self.modelos])
            print('Modelos Raspberry cargados:', list(self.modelos), flush=True)
        except Exception as error:                                   # noqa: BLE001
            self.app.update(error='No se pudieron cargar los modelos: ' + str(error))
            return
        while True:
            ventana = self.cola.get()
            nombre = self.app.s['modelo_raspi']
            if nombre not in self.modelos:
                continue
            t0 = time.perf_counter()
            if UMBRAL_QUIETO_G and float(self.np.linalg.norm(ventana, axis=1).std()) < UMBRAL_QUIETO_G:
                clase, conf, ms = 'quieto', 1.0, (time.perf_counter() - t0) * 1000
            else:
                res, _ = self.inf04.inferir({nombre: self.modelos[nombre]}, ventana)
                clase, conf, ms = res[nombre]
            self.app.update(pred=dict(lugar='Raspberry', modelo=nombre, clase=clase,
                                      conf=None if conf != conf else round(conf, 3), ms=round(ms, 3),
                                      t=time.time()))

    def muestra(self, x, y, z):
        e = 8 / 32768                                    # cuentas -> g (rango ±8 g, igual que el dataset)
        self.acum[0] += x * e; self.acum[1] += y * e; self.acum[2] += z * e
        self.n_acum += 1
        if self.n_acum < self.decim:
            return
        self.ventana.append([a / self.decim for a in self.acum])
        self.acum, self.n_acum = [0.0, 0.0, 0.0], 0
        if len(self.ventana) > 100:
            del self.ventana[0]
        self.nuevas += 1
        if len(self.ventana) == 100 and self.nuevas >= 50 and self.listo:
            self.nuevas = 0
            try:
                self.cola.put_nowait(self.np.array(self.ventana, dtype=self.np.float32))
            except queue.Full:
                pass                                     # el modelo va atrasado: se salta esta ventana


class App:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = threading.Lock()
        self.commands = queue.Queue(maxsize=8)
        self.quit = threading.Event()
        self.ready = queue.Queue()
        self.recorder = None
        self.last_seq = None
        self.started = None
        self.s = dict(connected=False, active=False, stopping=False, pending=False, exporting=False,
            hz=400, range_g=8, received=0, blocks=0, gaps=0, firmware={},
            loss_pct=None, loss_exact=False, missing=0, complete=False, duration=0,
            preview=[], file=None, error='', phase='Esperando ESP32', session=None,
            # Tarea 2
            lugar='raspi', modelo_raspi='RF', modelo_esp32='?', heap_esp32=None, heap_min_esp32=None,
            pred=None, modelos_raspi=[], muestras=True,
            sujeto='', etiqueta='')                                  # RF2: etiquetado desde la GUI
        self.inferencia = InferenciaRaspi(self)

    def update(self, **values):
        with self.lock:
            self.s.update(values)

    def status(self):
        with self.lock:
            data = dict(self.s)
            data['preview'] = list(self.s['preview'])
            return data

    def command(self, action, hz=None, lugar=None, modelo=None, sujeto=None, etiqueta=None):
        with self.lock:
            if action == 'modelo':                                   # Tarea 2
                if modelo not in MODELOS_T2:
                    raise ValueError('Modelo invalido')
                if lugar == 'raspi':
                    self.s.update(modelo_raspi=modelo)
                    return
                if not self.s['connected']:
                    raise ValueError('ESP32 desconectado')
                self.commands.put_nowait(f'MODELO {modelo}\n'.encode())
                return
            if not self.s['connected']:
                raise ValueError('ESP32 desconectado')
            if action == 'start':
                if self.s['exporting']:
                    raise ValueError('Espera a que termine la descarga CSV')
                if self.s['active'] or self.s['pending']:
                    raise ValueError('Ya hay una captura activa o pendiente')
                if type(hz) is not int or hz not in RATES:
                    raise ValueError('Frecuencia invalida')
                lugar = 'esp32' if lugar == 'esp32' else 'raspi'          # Tarea 2
                wire = (f'START {hz} ESP32\n' if lugar == 'esp32' else f'START {hz}\n').encode()
                self.commands.put_nowait(wire)
                sujeto = ''.join(ch for ch in str(sujeto or '').strip().lower() if ch.isalnum() or ch in '-_')[:32]   # RF2
                etiqueta = etiqueta if etiqueta in ETIQUETAS else ''
                self.s.update(pending=True, hz=hz, lugar=lugar, pred=None, phase='Configurando sensor', error='',
                              sujeto=sujeto, etiqueta=etiqueta)
            elif action == 'stop':
                if not self.s['active'] or self.s['stopping']:
                    raise ValueError('No hay captura para detener')
                self.commands.put_nowait(b'STOP\n')
                self.s.update(stopping=True, phase='Deteniendo y guardando')
            else:
                raise ValueError('Accion invalida')

    def _loss(self, final=False):
        # Durante la captura se muestra solo un limite inferior: aun hay datos en vuelo.
        f = self.s['firmware']
        if final:
            total = max(self.s['received'], int(f.get('produced', 0)))
            missing = max(0, total - self.s['received'])
        else:
            missing = max(self.s['gaps'], int(f.get('fifo_skipped', 0)) + int(f.get('queue_dropped', 0)))
            total = max(self.s['received'] + missing, int(f.get('produced', 0)))
        self.s['missing'] = missing
        self.s['loss_pct'] = missing * 100 / total if total else None
        self.s['loss_exact'] = bool(final and f.get('loss_exact') and f.get('complete'))

    def frame(self, kind, session, payload, raw):
        if kind == 6:
            meta = json.loads(payload)
            if meta.get('protocol') != 'IMU2':
                raise ValueError('Firmware incompatible')
            self.update(phase='ESP32 listo')
            return
        if kind == 7:                                                # Tarea 2: predicción del ESP32
            p = json.loads(payload)
            self.update(modelo_esp32=p['modelo'], pred=dict(lugar='ESP32', modelo=p['modelo'], clase=p['clase'],
                        conf=p['conf'], ms=p['t_us'] / 1000, t=time.time()))
            return
        if kind == 8:                                                # Tarea 2: modelo activo del ESP32
            m = json.loads(payload)
            self.update(modelo_esp32=m['modelo_activo'], heap_esp32=m.get('heap_libre'), heap_min_esp32=m.get('heap_minimo'))
            return
        if kind == 5:
            reason = json.loads(payload).get('error', 'Error ESP32')
            raise ValueError(reason)
        if kind == 1:
            if self.recorder is not None:
                raise ValueError('BEGIN durante otra captura')
            meta = json.loads(payload)
            hz = meta['hz']
            if hz not in RATES or meta.get('sample_bytes') != SAMPLE.size or meta.get('range_g') != 8:
                raise ValueError('Metadatos de captura incompatibles')
            self.inferencia.reiniciar(hz)                            # Tarea 2
            self.s['muestras'] = meta.get('muestras', True)
            self.recorder = Recorder(self.folder, session)
            self.recorder.append(raw)
            self.last_seq, self.started = None, time.monotonic()
            self.update(active=True, stopping=False, pending=False, hz=hz, range_g=8,
                session=session, received=0, blocks=0, gaps=0, firmware={}, missing=0,
                loss_pct=None, loss_exact=False, complete=False, duration=0,
                preview=[], file=str(self.recorder.path), error='', phase='Capturando')
            return
        if self.recorder is None or session != self.s['session']:
            raise ValueError('Bloque fuera de sesion')
        if kind == 2:
            if not payload or len(payload) % SAMPLE.size or len(payload) // SAMPLE.size > 64:
                raise ValueError('Tamano de bloque de muestras invalido')
            count = 0
            gaps = 0
            preview = []
            scale = self.s['range_g'] * 9.80665 / 32768
            for seq, x, y, z in SAMPLE.iter_unpack(payload):
                expected = 0 if self.last_seq is None else self.last_seq + 1
                if seq < expected:
                    raise ValueError('Muestra duplicada o secuencia regresiva')
                gaps += seq - expected
                self.last_seq = seq
                count += 1
                if self.s['lugar'] == 'raspi':                       # Tarea 2: inferencia en la Raspberry
                    self.inferencia.muestra(x, y, z)
                # Conservar 1 de cada ~50 Hz para el navegador; el archivo conserva todas.
                if seq % max(1, self.s['hz'] // 50) == 0:
                    preview.append([seq / self.s['hz'], x * scale, y * scale, z * scale])
            self.recorder.append(raw)
            with self.lock:
                self.s['received'] += count
                self.s['blocks'] += 1
                self.s['gaps'] += gaps
                self.s['duration'] = time.monotonic() - self.started
                self.s['preview'] = (self.s['preview'] + preview)[-500:]
                self._loss()
        elif kind in (3, 4):
            f = json.loads(payload)
            for key in ('produced', 'captured', 'tx', 'fifo_skipped', 'queue_dropped'):
                if type(f.get(key)) is not int or f[key] < 0:
                    raise ValueError('Contadores de firmware invalidos')
            self.recorder.append(raw)
            with self.lock:
                self.s['firmware'] = f
                self._loss(kind == 4)
            if kind == 4:
                consistent = f['tx'] == self.s['received'] and f['captured'] + f['fifo_skipped'] == f['produced'] and f['captured'] == f['tx'] + f['queue_dropped']
                if not self.s.get('muestras', True):                 # Tarea 2: modo ESP32 sin muestras
                    consistent = f['tx'] == self.s['received'] == 0
                complete = bool(f.get('complete') and consistent)
                self.recorder.finish(complete)
                path = self.recorder.path
                report = self.status()
                report.update(complete=complete, active=False, stopping=False, pending=False,
                              file=str(path), phase='Captura guardada' if complete else 'Captura incompleta')
                if not consistent:
                    report.update(error='Contadores finales no concuerdan', loss_exact=False)
                report_path = path.with_suffix('.json')
                report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
                self.recorder = None
                self.update(**report)
                print(f'END recibidas={report["received"]} faltantes={report["missing"]} archivo={path}', flush=True)

    def disconnect(self, reason):
        interrupted = self.recorder is not None
        if self.recorder:
            try:
                self.recorder.finish(False)
            except OSError as error:
                reason += '; ' + str(error)
            path = self.recorder.path
            report = self.status()
            report.update(complete=False, active=False, connected=False, loss_exact=False,
                          error=reason, file=str(path), phase='Captura interrumpida')
            try:
                path.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            except OSError:
                pass
            self.recorder = None
        self.update(connected=False, active=False, pending=False, stopping=False,
                    error=reason, phase='Conexion cerrada')
        if interrupted:
            self.update(complete=False, loss_exact=False)

    def run(self, host='0.0.0.0', port=5000):
        try:
            with socket.socket() as server:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind((host, port))
                server.listen(1)
                server.settimeout(.2)
                self.ready.put(server.getsockname()[1])
                while not self.quit.is_set():
                    try:
                        conn, address = server.accept()
                    except socket.timeout:
                        continue
                    decoder = Decoder()
                    # Limpiar comandos de una conexion previa.
                    while True:
                        try: self.commands.get_nowait()
                        except queue.Empty: break
                    self.update(connected=True, phase='Verificando firmware', error='')
                    pending_since = None
                    try:
                        with conn:
                            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
                            conn.settimeout(1)
                            while not self.quit.is_set():
                                try:
                                    command = self.commands.get_nowait()
                                except queue.Empty:
                                    command = None
                                if command:
                                    conn.sendall(command)
                                    pending_since = time.monotonic()
                                if self.recorder and self.recorder.error:
                                    raise OSError('Fallo de disco: ' + str(self.recorder.error))
                                if pending_since is not None:
                                    waiting = self.s['pending'] or self.s['stopping']
                                    if not waiting: pending_since = None
                                    elif time.monotonic() - pending_since > 8:
                                        raise TimeoutError('El ESP32 no confirmo START/STOP en 8 segundos')
                                ready, _, _ = select.select([conn], [], [], .02)
                                if not ready: continue
                                chunk = conn.recv(65536)
                                if not chunk:
                                    raise ConnectionError('ESP32 desconectado antes de confirmar el cierre' if self.recorder else 'ESP32 desconectado')
                                for item in decoder.feed(chunk):
                                    self.frame(*item)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        self.disconnect(str(error))
                        print('Conexion:', error, flush=True)
                    finally:
                        if self.recorder:
                            self.disconnect('Receptor detenido')
                        self.update(connected=False)
        except OSError as error:
            self.ready.put(error)
            self.update(error=str(error), phase='Error al abrir puerto TCP')


def web_handler(app, page):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def reply(self, code, data, mime='application/json'):
            if isinstance(data, dict): data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError): pass
        def do_GET(self):
            url = urlparse(self.path)
            path = url.path
            if path == '/': return self.reply(200, page, 'text/html; charset=utf-8')
            if path == '/api/status': return self.reply(200, app.status())
            if path == '/api/files':
                try:
                    files = sorted((p for p in app.folder.glob('*.imu2')
                                    if p.is_file() and not p.name.endswith('.partial.imu2')),
                                   key=lambda p: p.name, reverse=True)
                    return self.reply(200, {'files': [p.name for p in files[:200]]})
                except OSError as error:
                    return self.reply(500, {'error': str(error)})
            if path == '/api/csv':
                with app.lock:
                    if app.s['active'] or app.s['pending'] or app.s['exporting']:
                        return self.reply(409, {'error': 'Deten y guarda la captura antes de descargar CSV'})
                    app.s['exporting'] = True
                headers_sent = False
                try:
                    name = parse_qs(url.query).get('file', [''])[0]
                    source = (app.folder / name).resolve()
                    if (not name or Path(name).name != name or source.parent != app.folder.resolve()
                        or not name.endswith('.imu2') or name.endswith('.partial.imu2') or not source.is_file()):
                        return self.reply(404, {'error': 'Captura terminada no encontrada'})
                    # Convertir en disco temporal, sin cargar 200000 filas en RAM.
                    with tempfile.TemporaryDirectory(prefix='csv_', dir=app.folder) as folder:
                        target = Path(folder) / 'download.csv'
                        export_csv(source, target, require_end=True)
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/csv; charset=utf-8')
                        self.send_header('Content-Length', str(target.stat().st_size))
                        self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(source.with_suffix('.csv').name))
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        headers_sent = True
                        with target.open('rb') as file:
                            while True:
                                chunk = file.read(65536)
                                if not chunk: break
                                self.wfile.write(chunk)
                    return
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
                    if headers_sent:
                        self.close_connection = True
                        return
                    return self.reply(500, {'error': str(error)})
                finally:
                    app.update(exporting=False)
            self.reply(404, {'error': 'No existe'})
        def do_POST(self):
            try:
                if self.path != '/api/control': return self.reply(404, {'error': 'No existe'})
                # Control desde el mismo origen; no admitir peticiones de paginas ajenas.
                origin = self.headers.get('Origin')
                if origin and origin != 'http://' + self.headers.get('Host', ''):
                    return self.reply(403, {'error': 'Origen no permitido'})
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n <= 512: raise ValueError('Solicitud invalida')
                self.connection.settimeout(2)
                data = json.loads(self.rfile.read(n))
                app.command(data['action'], data.get('hz'), data.get('lugar'), data.get('modelo'),
                            data.get('sujeto'), data.get('etiqueta'))
                self.reply(200, {'ok': True})
            except (ValueError, TypeError, KeyError, OSError, queue.Full) as error:
                self.reply(400, {'error': str(error)})
    return Handler


def export_csv(source, target, require_end=False):
    """Conversion fuera del camino de captura. Incluso archivos parciales son recuperables."""
    hz, scale = None, None
    rows, ended = 0, False
    # RF2: sujeto, etiqueta y parámetros de la sesión salen del .json que se guarda junto a la captura
    try:
        info = json.loads(Path(source).with_suffix('.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        info = {}
    sujeto, etiqueta, rango = info.get('sujeto', ''), info.get('etiqueta', ''), None
    with Path(source).open('rb') as binary, Path(target).open('x', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['timestamp_ms', 'sujeto', 'ax', 'ay', 'az', 'label',            # formato del curso (g)
                         'seq', 't_nominal_s', 'acc_x_ms2', 'acc_y_ms2', 'acc_z_ms2', 'raw_x', 'raw_y', 'raw_z',
                         'hz', 'range_g', 'sesion'])
        while True:
            header = binary.read(16)
            if not header: break
            if len(header) < 16:
                if require_end: raise ValueError('Cabecera truncada')
                break
            magic, version, kind, n, session, number = HEADER.unpack(header)
            if magic != b'IMU2' or version != 1 or n > MAX_PAYLOAD:
                raise ValueError('Archivo no compatible')
            payload = binary.read(n)
            if len(payload) < n:
                if require_end: raise ValueError('Bloque truncado')
                break
            if kind == 1:
                meta = json.loads(payload)
                hz, scale, rango = meta['hz'], meta['range_g'] * 9.80665 / 32768, meta['range_g']
            elif kind == 2:
                if hz is None: raise ValueError('Falta BEGIN')
                if not payload or len(payload) % SAMPLE.size: raise ValueError('Muestras incompletas')
                for seq, x, y, z in SAMPLE.iter_unpack(payload):
                    g = rango / 32768
                    writer.writerow([f'{seq * 1000 / hz:.3f}', sujeto, f'{x*g:.5f}', f'{y*g:.5f}', f'{z*g:.5f}', etiqueta,
                                     seq, f'{seq / hz:.9f}', x*scale, y*scale, z*scale, x, y, z, hz, rango, f'{session:08x}'])
                    rows += 1
            elif kind == 4:
                ended = True
        if require_end and not ended: raise ValueError('Falta END; captura incompleta')
    return rows


def main():
    parser = argparse.ArgumentParser(description='BMI270 FIFO TCP + panel web local')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--web-host', default='127.0.0.1')
    parser.add_argument('--web-port', type=int, default=8080)
    parser.add_argument('--folder', type=Path, default=Path.home() / 'Documents/tic3/sensores_fifo')
    parser.add_argument('--export', type=Path, help='Convertir un .imu2 a CSV sin iniciar receptor')
    parser.add_argument('--csv', type=Path, help='Ruta CSV de salida; debe ser nueva')
    args = parser.parse_args()
    if args.export:
        target = args.csv or args.export.with_suffix('.csv')
        print('Filas exportadas:', export_csv(args.export, target), '->', target)
        return
    app = App(args.folder.expanduser())
    page = Path(__file__).with_name('panel_tarea2.html').read_bytes()      # Tarea 2
    with ThreadingHTTPServer((args.web_host, args.web_port), web_handler(app, page)) as web:
        web.daemon_threads = True
        worker = threading.Thread(target=app.run, args=(args.host, args.port), daemon=True)
        worker.start()
        result = app.ready.get(timeout=3)
        if isinstance(result, Exception): raise result
        print(f'ESP32 TCP :{result} | Panel http://{args.web_host}:{web.server_port} | Datos {app.folder}', flush=True)
        try: web.serve_forever(poll_interval=.2)
        except KeyboardInterrupt: pass
        finally:
            app.quit.set()
            worker.join(timeout=7)


if __name__ == '__main__':
    main()
