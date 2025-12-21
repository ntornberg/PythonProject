import json

t = json.load(open('c1a3188d-6d47-46c9-a32d-03b61d8feac9_telemetry.json'))
d = t['computed_telemetry']

print(f'Total telemetry entries: {len(d)}')
print('First few entries:')
for e in d[:5]:
    print(f"  Frame {e['frame_number']}: lat={e.get('latitude')}, lon={e.get('longitude')}")

print('...')

# Find valid GPS entries
valid = [e for e in d if e.get('latitude') and e.get('longitude') and e['latitude'] != 0]
print(f'Valid GPS entries: {len(valid)}')
print(f'First valid: frame {valid[0]["frame_number"]}')
print(f'Last valid: frame {valid[-1]["frame_number"]}')

# Build a set of valid frame numbers for quick lookup
valid_frames = set(e['frame_number'] for e in valid)
print(f'\nValid frame range: {min(valid_frames)} to {max(valid_frames)}')

