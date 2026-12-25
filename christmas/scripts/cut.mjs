// Puts filmed takes together, as film/cuts.mjs says, and brings them to the loudness phones and sites expect.
// usage: node scripts/cut.mjs TAKES_DIR OUT_DIR [NAME ...]     TAKES_DIR has a folder for each shape, wide, tape and tall, as scripts/film.mjs filled it; the tune is TAKES_DIR/tune.wav
//        Each film comes as NAME.mp4 to post (1080 lines, or 1080 across upright); a 4:3 one also as NAME-bars.mp4 (16:9 between black bars) and NAME-vertical.mp4; and as NAME-1440p.mp4.
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { cuts } from '../film/cuts.mjs';

const [, , from, out, ...asked] = process.argv, PEAK = -1.5, rate = 48000;
mkdirSync(out, { recursive: true });
const ff = (...a) => execFileSync('ffmpeg', ['-v', 'error', '-y', ...a], { stdio: ['ignore', 'inherit', 'inherit'] });

for (const name of asked.length ? asked : Object.keys(cuts)) {
  const { shape, shots, music } = cuts[name], total = shots.reduce((s, [, a, b]) => s + b - a, 0), sound = join(out, `.${name}.wav`), n = shots.length;
  // Without a tune there is mostly snow to hear, and that is not to be made a roar.
  // Sound first: each take cut hard with its picture, eased over a hundredth of a second so that it does not click.
  const waves = shots.flatMap(([t]) => ['-i', join(from, shape, `${t}.wav`)]);
  let g = shots.map(([, a, b], i) => `[${i}]atrim=${a}:${b},asetpts=PTS-STARTPTS,afade=t=in:d=0.012,afade=t=out:st=${b - a - 0.012}:d=0.012[a${i}];`).join('') + `${shots.map((_, i) => `[a${i}]`).join('')}concat=n=${n}:v=0:a=1[own]`;
  if (music !== undefined) {
    waves.push('-i', join(from, 'tune.wav'));
    // The tune comes off a tape of its own: no lows, no highs, and it wavers.
    g += `;[${n}]atrim=${music}:${music + total},asetpts=PTS-STARTPTS,highpass=f=120,lowpass=f=7500,vibrato=f=0.7:d=0.035,volume=2.5dB,afade=t=in:d=2,afade=t=out:st=${total - 5}:d=5[tune];[own]volume=-1dB[low];[low][tune]amix=inputs=2:normalize=0[own2]`;
  }
  const mix = music === undefined ? '[own]' : '[own2]';
  ff(...waves, '-filter_complex', g, '-map', mix, '-ar', String(rate), '-c:a', 'pcm_f32le', sound);
  const said = spawnSync('ffmpeg', ['-hide_banner', '-nostats', '-i', sound, '-af', 'ebur128=framelog=quiet', '-f', 'null', '-'], { encoding: 'utf8' }).stderr, is = Number(said.match(/I:\s+(-?[\d.]+) LUFS/)[1]), gain = (music === undefined ? -22 : -17) - is;
  const loud = `volume=${gain.toFixed(2)}dB,alimiter=limit=${(10 ** (PEAK / 20)).toFixed(4)}:attack=4:release=120:level=0:latency=1`;

  const pictures = shots.flatMap(([t, a, b]) => ['-ss', String(a), '-t', String(b - a), '-i', join(from, shape, `${t}.mkv`)]);
  const joined = `${shots.map((_, i) => `[${i}:v]setpts=PTS-STARTPTS[v${i}];`).join('')}${shots.map((_, i) => `[v${i}]`).join('')}concat=n=${n}:v=1:a=0`;
  const sizes = { wide: { '': 'scale=1920:1080', '-1440p': 'null' }, tape: { '': 'scale=1440:1080', '-bars': 'scale=1440:1080,pad=1920:1080:240:0:black', '-vertical': 'scale=1080:810,pad=1080:1920:0:555:black', '-1440p': 'null' }, tall: { '': 'crop=1080:1920' } }[shape];
  const kinds = Object.entries(sizes), split = `${joined},split=${kinds.length}${kinds.map((_, i) => `[s${i}]`).join('')};${kinds.map(([, f], i) => `[s${i}]${f}:flags=lanczos,setsar=1[o${i}]`.replace('null:flags=lanczos', 'null').replace(/(pad=[^,]*|crop=[^,]*):flags=lanczos/, '$1').replace(/scale=(\d+:\d+),/, 'scale=$1:flags=lanczos,')).join(';')};[${n}:a]${loud},asplit=${kinds.length}${kinds.map((_, i) => `[b${i}]`).join('')}`;
  ff(...pictures, '-i', sound, '-filter_complex', split, ...kinds.flatMap(([k], i) => ['-map', `[o${i}]`, '-map', `[b${i}]`, '-c:v', 'h264_nvenc', '-preset', 'p5', '-tune', 'hq', '-rc', 'vbr', '-b:v', k === '-1440p' ? '45M' : '22M', '-maxrate', k === '-1440p' ? '60M' : '30M', '-bufsize', '60M',
    '-profile:v', 'high', '-g', '120', '-bf', '2', '-spatial-aq', '1', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '320k', '-ar', String(rate), '-movflags', '+faststart', join(out, `${name}${k}.mp4`)]));
  rmSync(sound);
  console.log(`${name}: ${total.toFixed(1)} s, was ${is} LUFS, raised by ${gain.toFixed(1)} dB`);
}
