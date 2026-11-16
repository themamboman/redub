#!/usr/bin/env node
/**
 * redub - replace spoken dialogue in a video with English speech while keeping
 * the original music and effects.
 *
 * Each pipeline stage is a subcommand. Stages read the previous stage's outputs
 * and write their own, so a run is resumable and individual stages are
 * skippable when their outputs already exist (--force redoes them).
 */

import { Command } from 'commander';
import { config as loadDotenv } from 'dotenv';
import { log, RedubError, setVerbose } from './core/log.js';
import { REDUB_VERSION } from './core/project.js';
import { doctorCommand } from './stages/doctor.js';
import { extractCommand, extractReferenceCommand } from './stages/extract.js';
import { estimateCommand } from './stages/estimate.js';
import { detectLanguageCommand } from './stages/detect-language.js';
import { retryFailedCommand } from './stages/retry-failed.js';
import { mixScaleProbeCommand } from './stages/mix-scale-probe.js';
import { closeRunLog, openRunLog } from './core/run-log.js';
import { Project } from './core/project.js';
import { fitCommand } from './stages/fit.js';
import { initCommand } from './stages/init.js';
import { mixCommand } from './stages/mix.js';
import { redoLineCommand } from './stages/redo-line.js';
import { importReviewCommand, reviewCommand } from './stages/review.js';
import { splitSuggestCommand } from './stages/split-suggest.js';
import { detectGroupCommand } from './stages/detect-group.js';
import { diarizeCheckCommand } from './stages/diarize-check.js';
import { groupAutoCommand } from './stages/group-auto.js';
import { diarizeDiagnoseCommand } from './stages/diarize-diagnose.js';
import { resegmentCommand } from './stages/resegment.js';
import { reviewUiCommand } from './stages/review-ui.js';
import { runCommand, statusCommand } from './stages/run.js';
import { separateCommand, separateOnlyCommand } from './stages/separate.js';
import { synthesizeCommand } from './stages/synthesize.js';
import { transcribeCommand } from './stages/transcribe.js';
import { translateCommand } from './stages/translate.js';
import {
  cloneDeleteCommand,
  cloneQueryCommand,
  cloneSampleCommand,
  parseIdList,
} from './stages/clone-sample.js';
import { enrollVoicesCommand } from './stages/enroll-voices.js';
import { planVoicesCommand } from './stages/plan-voices.js';
import { voicesCommand } from './stages/voices.js';

loadDotenv({ quiet: true });

const program = new Command();

program
  .name('redub')
  .description(
    'Replace spoken dialogue in a video with English speech, keeping the original music and effects.',
  )
  .version(REDUB_VERSION)
  .option('-v, --verbose', 'verbose logging', false)
  .hook('preAction', (thisCommand) => {
    setVerbose(Boolean(thisCommand.opts().verbose));
  });

program
  .command('doctor')
  .description('check ffmpeg, ffprobe, python and credentials, and report what is missing')
  .action(async () => {
    await doctorCommand();
  });

program
  .command('init')
  .description('create a project directory and record source metadata')
  .argument('<name>', 'project name')
  .argument('<videoPath>', 'path to the source video')
  .option('--start <timecode>', 'start of a trimmed working clip (HH:MM:SS)')
  .option('--duration <seconds>', 'length of the trimmed working clip, in seconds')
  .option(
    '--audio-track <index>',
    'source audio stream index to dub (required when the file has more than one audio stream)',
    (v) => Number(v),
  )
  .option('--audio-stream <index>', 'alias for --audio-track', (v) => Number(v))
  .option('--force', 'reinitialize an existing project', false)
  .action(async (name: string, videoPath: string, opts) => {
    await initCommand(name, videoPath, opts);
  });

program
  .command('extract')
  .description('extract the chosen audio track to a 44.1 kHz stereo WAV')
  .argument('<name>', 'project name')
  .option('--force', 'redo this stage', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'extract', () => extractCommand(name, opts));
  });

program
  .command('extract-reference')
  .description('decode one audio stream to WAV with no processing (official dub reference)')
  .argument('<name>', 'project name')
  .requiredOption('--audio-track <index>', 'stream index to extract', (v) => Number(v))
  .option('--output <file>', 'destination wav (default projects/<name>/reference_eng.wav)')
  .action(async (name: string, opts) => {
    await extractReferenceCommand(name, { audioTrack: opts.audioTrack, output: opts.output });
  });

program
  .command('detect-language')
  .description('ASR a 60s sample with no language hint and store Mandarin vs Cantonese')
  .argument('<name>', 'project name')
  .option('--force', 'probe again even if already stored', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'detect-language', () => detectLanguageCommand(name, opts));
  });

program
  .command('estimate')
  .description('print expected segments, TTS characters, API cost and wall-clock from zu/zu2/zu3 rates')
  .argument('<name>', 'project name')
  .action(async (name: string) => {
    await estimateCommand(name);
  });

program
  .command('separate')
  .description('split the audio into dialogue and background stems')
  .argument('<name>', 'project name')
  .option('--backend <backend>', 'audio-separator or demucs (overrides config)')
  .option('--device <device>', 'auto, directml, cuda or cpu (overrides config)')
  .option('--chunk-seconds <seconds>', 'chunk length; 0 derives it from VRAM', (v) => Number(v))
  .option('--force', 'redo this stage', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'separate', () => separateCommand(name, opts));
  });

program
  .command('separate-only')
  .description('run separation on a WAV without a project, for offloading to a GPU box')
  .argument('<input>', 'path to a WAV file')
  .option('--out-dir <dir>', 'where to write dialogue.wav and background.wav')
  .option('--project <name>', 'write the stems straight into projects/<name>/')
  .option('--backend <backend>', 'audio-separator or demucs (overrides config)')
  .option('--model <model>', 'separation model (overrides config)')
  .option('--device <device>', 'auto, directml, cuda or cpu (overrides config)')
  .option('--chunk-seconds <seconds>', 'chunk length; 0 derives it from VRAM', (v) => Number(v))
  .action(async (input: string, opts) => {
    await separateOnlyCommand(input, opts);
  });

program
  .command('transcribe')
  .description('transcribe the dialogue stem into timed, speaker-labelled segments')
  .argument('<name>', 'project name')
  .option('--provider <provider>', 'filetrans, chunked or whisperLocal (overrides config)')
  .option(
    '--model <id>',
    'chunked ASR model override, for A/B (qwen-audio-3.0-asr-flash or qwen3-asr-flash)',
  )
  .option(
    '--language <codes>',
    'comma-separated language hints, remembered per project (zh for qwen-audio; yue for qwen3)',
  )
  .option('--speakers <count>', 'hint for the number of distinct voices (2-100)', (v) => Number(v))
  .option('--no-diarization', 'skip speaker labelling; every segment becomes UNKNOWN')
  .option('--no-hotwords', 'do not bias recognition with glossary terms')
  .option('--keep-upload', 'leave the uploaded audio in object storage after the job finishes', false)
  .option(
    '--reshape-only',
    're-derive segments from the archived transcript without calling the API',
    false,
  )
  .option('--force', 'redo this stage, which calls the paid ASR API again', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'transcribe', () => transcribeCommand(name, opts));
  });

program
  .command('review')
  .description('write segments.review.csv for editing speakers and transcript text')
  .argument('<name>', 'project name')
  .option('--force', 'rewrite the CSV from segments.json', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'review', () => reviewCommand(name, opts));
  });

program
  .command('import-review')
  .description('apply segments.review.csv (and speakers.map.csv) back onto segments.json')
  .argument('<name>', 'project name')
  .action(async (name: string) => {
    await importReviewCommand(name);
  });

program
  .command('split-suggest')
  .description('propose child CSV rows that split a merged ASR segment at pauses and repeats')
  .argument('<name>', 'project name')
  .argument('<id>', 'segment id to split')
  .action(async (name: string, id: string) => {
    await splitSuggestCommand(name, id);
  });

program
  .command('detect-group')
  .description('flag likely group/chant lines (does not change kind); write scores and suggested splits')
  .argument('<name>', 'project name')
  .option('--skip-llm', 'skip the transcript LLM pass', false)
  .option('--min-score <n>', 'flag cutoff (overrides config.groupDetect.minScore)')
  .action(async (name: string, opts) => {
    const minScoreRaw = opts.minScore as string | undefined;
    const minScore = minScoreRaw === undefined ? undefined : Number(minScoreRaw);
    if (minScore !== undefined && !Number.isFinite(minScore)) {
      throw new RedubError(`--min-score ${JSON.stringify(minScoreRaw)} is not a number.`);
    }
    await detectGroupCommand(name, { skipLlm: Boolean(opts.skipLlm), minScore });
  });

program
  .command('group-auto')
  .description('apply the unattended kind=group rule (config.groupDetect.autoApply) to an existing project')
  .argument('<name>', 'project name')
  .option('--dry-run', 'show what would change without writing anything', false)
  .action(async (name: string, opts) => {
    await groupAutoCommand(name, { dryRun: Boolean(opts.dryRun) });
  });

program
  .command('diarize-check')
  .description('filetrans speaker_count probes plus local ECAPA clustering; writes cluster-keyed speakers.map.csv')
  .argument('<name>', 'project name')
  .option('--speakers <list>', 'comma-separated speaker_count hints (default 4,6,8)')
  .option('--skip-filetrans', 'only run local embeddings', false)
  .option('--force', 'redo filetrans probes even if raw-speakers-N.json exists', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'diarize-check', () =>
      diarizeCheckCommand(name, {
        speakers: opts.speakers,
        skipFiletrans: Boolean(opts.skipFiletrans),
        force: Boolean(opts.force),
      }),
    );
  });

program
  .command('diarize-diagnose')
  .description('per-line cluster samples plus intra-line ECAPA/F0 speaker-change flags; does not import-review')
  .argument('<name>', 'project name')
  .action(async (name: string) => {
    await withRunLog(name, 'diarize-diagnose', () => diarizeDiagnoseCommand(name));
  });

program
  .command('resegment')
  .description('split ASR lines at pyannote turns; write asr/resegmented.json; does not import-review')
  .argument('<name>', 'project name')
  .option('--skip-pyannote', 'reuse asr/pyannote.json', false)
  .option('--force', 'rerun pyannote even if asr/pyannote.json exists', false)
  .action(async (name: string, opts) => {
    await withRunLog(name, 'resegment', () =>
      resegmentCommand(name, { skipPyannote: Boolean(opts.skipPyannote), force: Boolean(opts.force) }),
    );
  });

program
  .command('review-ui')
  .description('localhost HTML review of asr/resegmented.json; save writes segments.review.csv; does not import-review')
  .argument('<name>', 'project name')
  .option('--port <n>', 'local port (127.0.0.1 only, default 8765)', (v) => Number(v))
  .option('--skip-samples', 'do not rebuild pyannote combined review wavs', false)
  .action(async (name: string, opts) => {
    const port = opts.port as number | undefined;
    if (port !== undefined && (!Number.isInteger(port) || port < 1 || port > 65535)) {
      throw new RedubError(`--port ${JSON.stringify(opts.port)} is not a valid port.`);
    }
    await reviewUiCommand(name, { port, skipSamples: Boolean(opts.skipSamples) });
  });

program
  .command('plan-voices')
  .description('propose clone-instruct or a preset per named speaker; does not enroll')
  .argument('<name>', 'project name')
  .option('--force', 'recompute usable seconds and auto sample ids', false)
  .option(
    '--unattended',
    'presets by per-segment voice gender, splitting mixed speakers into _m/_f; no cloning',
    false,
  )
  .option('--groups <source>', 'unattended voice groups: auto (pyannote if present) or asr', 'auto')
  .option(
    '--proposal <name>',
    'unattended: write segments.<name>.json and speakers.<name>.json; leave the live files alone',
  )
  .action(async (name: string, opts) => {
    if (opts.groups !== 'auto' && opts.groups !== 'asr') {
      throw new RedubError(`--groups must be auto or asr, not ${JSON.stringify(opts.groups)}.`);
    }
    await planVoicesCommand(name, opts);
  });

program
  .command('enroll-voices')
  .description('build clone samples and enroll every pending clone-instruct speaker')
  .argument('<name>', 'project name')
  .action(async (name: string) => {
    await enrollVoicesCommand(name);
  });

program
  .command('translate')
  .description('translate lines into spoken English plus delivery notes')
  .argument('<name>', 'project name')
  .option('--force', 'redo this stage', false)
  .option('--missing', 'translate only lines without English, even if the stage is complete', false)
  .action(async (name: string, opts) => {
    await translateCommand(name, opts);
  });

program
  .command('voices')
  .description('assign a TTS voice to each speaker label')
  .argument('<name>', 'project name')
  .option('--force', 'regenerate default assignments', false)
  .action(async (name: string, opts) => {
    await voicesCommand(name, opts);
  });

program
  .command('clone-sample')
  .description('cut dialogue-stem slices into a clean clone-enrollment WAV')
  .argument('<name>', 'project name')
  .option('--ids <list>', 'comma-separated segment ids to include')
  .option('--speaker <label>', 'include every line for this speaker')
  .option('--diarized-speaker <id>', 'keep only this diarized speaker_N')
  .option('--exclude-ids <list>', 'comma-separated segment ids to drop')
  .option('--name <stem>', 'output filename stem under clone-samples/')
  .option('--max-seconds <seconds>', 'cap concatenated sample length', (v) => Number(v))
  .option('--language <code>', 'enrollment language_hints, e.g. zh or en')
  .option('--enroll', 'upload the sample and create a clone-instruct voice', false)
  .option('--probe', 'after enroll, synthesize three instructed takes (calm/angry/shouting)', false)
  .action(async (name: string, opts) => {
    await cloneSampleCommand(name, {
      ids: parseIdList(opts.ids),
      speaker: opts.speaker,
      diarizedSpeaker: opts.diarizedSpeaker,
      excludeIds: parseIdList(opts.excludeIds),
      name: opts.name,
      maxSeconds: opts.maxSeconds,
      language: opts.language,
      enroll: Boolean(opts.enroll),
      probe: Boolean(opts.probe),
    });
  });

program
  .command('clone-query')
  .description('print query_voice details JSON for an enrolled voice id')
  .argument('<voice-id>', 'enrolled voice id')
  .action(async (voiceId: string) => {
    await cloneQueryCommand(voiceId);
  });

program
  .command('clone-delete')
  .description('delete an enrolled clone-instruct voice (does not restore free quota)')
  .argument('<voice-id>', 'enrolled voice id')
  .action(async (voiceId: string) => {
    await cloneDeleteCommand(voiceId);
  });

program
  .command('synthesize')
  .description('speak each English line with Qwen-TTS')
  .argument('<name>', 'project name')
  .option('--force', 'ignore the per-line cache and resynthesize everything', false)
  .option('--ids <list>', 'comma-separated segment ids to resynthesize')
  .action(async (name: string, opts) => {
    await synthesizeCommand(name, { force: Boolean(opts.force), ids: parseIdList(opts.ids) });
  });

program
  .command('fit')
  .description('time-compress each TTS take into its original dialogue slot')
  .argument('<name>', 'project name')
  .option('--force', 'redo this stage', false)
  .option('--ids <list>', 'comma-separated segment ids to refit')
  .action(async (name: string, opts) => {
    await fitCommand(name, { force: Boolean(opts.force), ids: parseIdList(opts.ids) });
  });

program
  .command('mix')
  .description('mix fitted dialogue onto the background stem and mux with the working video')
  .argument('<name>', 'project name')
  .option('--force', 'redo this stage', false)
  .option('--output <file>', 'write this mkv instead of <name>.redub.mkv (relative to the project dir)')
  .action(async (name: string, opts) => {
    await mixCommand(name, { force: Boolean(opts.force), output: opts.output });
  });

program
  .command('run')
  .description('run remaining stages from extract through mix (imports an unedited review CSV)')
  .argument('<name>', 'project name')
  .option('--from <stage>', 'first stage to run (default extract)')
  .option('--until <stage>', 'last stage to run (default mix)')
  .option('--force', 'redo each stage in the range', false)
  .option(
    '--unattended',
    'skip review stops, presets by per-line voice gender (mixed speakers split _m/_f), no cloning, write <name>.redub-rough.mkv',
    false,
  )
  .action(async (name: string, opts) => {
    await withRunLog(name, 'run', () => runCommand(name, opts));
  });

program
  .command('status')
  .description('show which stages have completed for a project')
  .argument('<name>', 'project name')
  .action(async (name: string) => {
    await statusCommand(name);
  });

program
  .command('retry-failed')
  .description('rerun lines recorded in failures.json after a skipped 429/5xx or TTS fault')
  .argument('<name>', 'project name')
  .option('--stage <stage>', 'translate, synthesize or fit (default all three)')
  .action(async (name: string, opts) => {
    await withRunLog(name, 'retry-failed', () => retryFailedCommand(name, opts));
  });

program
  .command('mix-scale-probe')
  .description('mix 1500 synthetic tones over 2 hours and report RAM and placement')
  .option('--stop-after <n>', 'render this many new blocks then resume (crash-safety check)', (v) => Number(v))
  .option('--lines <n>', 'tone count (default 1500)', (v) => Number(v))
  .option('--duration <seconds>', 'timeline length (default 7200)', (v) => Number(v))
  .action(async (opts) => {
    await mixScaleProbeCommand({
      stopAfter: opts.stopAfter,
      lines: opts.lines,
      durationSeconds: opts.duration,
    });
  });

program
  .command('redo-line')
  .description('resynthesize, refit and remix a single line after editing translated.json')
  .argument('<name>', 'project name')
  .argument('<id>', 'segment id')
  .action(async (name: string, id: string) => {
    await redoLineCommand(name, id);
  });

async function withRunLog(name: string, command: string, fn: () => Promise<void>): Promise<void> {
  let opened = false;
  try {
    const project = new Project(name);
    if (project.exists()) {
      await openRunLog(project, command);
      opened = true;
    }
    await fn();
    if (opened) await closeRunLog(true);
  } catch (err) {
    if (opened) await closeRunLog(false);
    throw err;
  }
}

async function main(): Promise<void> {
  try {
    await program.parseAsync(process.argv);
  } catch (err) {
    if (err instanceof RedubError) {
      log.error(err.message);
      if (err.hint) process.stderr.write(`\n  ${err.hint}\n`);
      process.exitCode = 1;
      return;
    }
    throw err;
  }
}

void main();  
