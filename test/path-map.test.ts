import { describe, expect, it } from 'vitest';
import { mapPath, parsePathMap } from '../src/core/path-map.js';

describe('path map', () => {
  it('parses semicolon-separated prefix pairs and ignores junk', () => {
    expect(parsePathMap('J:=/media/david/TWOTB; K:\\=/mnt/k ;bad;=x;y=')).toEqual([
      ['J:', '/media/david/TWOTB'],
      ['K:\\', '/mnt/k'],
    ]);
    expect(parsePathMap(undefined)).toEqual([]);
  });

  it('maps a Windows drive path onto a Linux mount', () => {
    const map = parsePathMap('J:=/media/david/TWOTB');
    expect(mapPath('J:\\Videos\\misc\\Zu.mkv', map)).toBe('/media/david/TWOTB/Videos/misc/Zu.mkv');
    expect(mapPath('j:/Videos/Zu.mkv', map)).toBe('/media/david/TWOTB/Videos/Zu.mkv');
  });

  it('maps a Linux mount back to a drive with backslashes', () => {
    const map = parsePathMap('/media/david/TWOTB=J:');
    expect(mapPath('/media/david/TWOTB/Videos/Zu.mkv', map, '\\')).toBe('J:\\Videos\\Zu.mkv');
  });

  it('leaves unmatched paths alone', () => {
    expect(mapPath('C:\\x.mkv', parsePathMap('J:=/mnt/j'))).toBe('C:\\x.mkv');
  });
});
