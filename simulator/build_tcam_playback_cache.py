#!/usr/bin/env python3
"""Precompute compact 30 fps ball/person scene data for smooth web playback."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np


def read_events(index: Path, source_path: Path, routing_key: str):
    connection = sqlite3.connect(index)
    rows = connection.execute(
        "SELECT t,offset,length FROM events WHERE rk=? ORDER BY t", (routing_key,)
    ).fetchall()
    connection.close(); events=[]
    with source_path.open("rb") as source:
        for timestamp, offset, length in rows:
            source.seek(offset); envelope=json.loads(source.read(length));message=envelope.get("m",{})
            if routing_key == "ball":
                item=next((value for value in message.get("object",[]) if value.get("role")=="ball" and value.get("pose",{}).get("root")),None)
                if item:
                    events.append((float(timestamp),item["pose"]["root"][:3],float(item.get("status",{}).get("confidence") or 0)))
            else:
                people=[]
                for item in message.get("person",[]):
                    root=item.get("pose",{}).get("root")
                    if root: people.append(root[:3])
                events.append((float(timestamp),people,0.0))
    return events


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fps",type=float,default=30);parser.add_argument("--max-people",type=int,default=32)
    args=parser.parse_args();connection=sqlite3.connect(args.index)
    metadata={key:json.loads(value) for key,value in connection.execute("SELECT key,value FROM metadata")};connection.close()
    source=Path(metadata["jsonl"]);first,last=float(metadata["first_t"]),float(metadata["last_t"])
    count=int((last-first)*args.fps)+1;timeline=first+np.arange(count,dtype=np.float64)/args.fps
    ball_events=read_events(args.index,source,"ball");person_events=read_events(args.index,source,"person")
    ball_t=np.asarray([item[0] for item in ball_events]);person_t=np.asarray([item[0] for item in person_events])
    ball_index=np.searchsorted(ball_t,timeline,side="right")-1;person_index=np.searchsorted(person_t,timeline,side="right")-1
    ball_root=np.zeros((count,3),np.float32);ball_age=np.full(count,np.inf,np.float32);ball_confidence=np.zeros(count,np.float32);ball_valid=ball_index>=0
    for frame,event_index in enumerate(ball_index):
        if event_index>=0:
            timestamp,root,confidence=ball_events[event_index];ball_root[frame,:len(root)]=root;ball_age[frame]=(timeline[frame]-timestamp)*1000;ball_confidence[frame]=confidence
    person_root=np.zeros((count,args.max_people,3),np.float32);person_mask=np.zeros((count,args.max_people),np.uint8);person_age=np.full(count,np.inf,np.float32)
    slot_position=np.zeros((args.max_people,3),np.float32);slot_velocity=np.zeros((args.max_people,3),np.float32)
    slot_misses=np.full(args.max_people,999,np.int32);hold_frames=max(1,round(.35*args.fps))
    for frame,event_index in enumerate(person_index):
        if event_index>=0:
            timestamp,people,_=person_events[event_index]
            detections=np.asarray([root for root in people if abs(root[0])<=55000 and abs(root[1])<=37000 and -3000<=root[2]<=5000],np.float32)
            unmatched_slots=set(np.where(slot_misses<=hold_frames)[0].tolist());available_slots=list(np.where(slot_misses>hold_frames)[0]);unmatched_detections=set(range(len(detections)))
            while unmatched_slots and unmatched_detections:
                slots=np.asarray(sorted(unmatched_slots));detected=np.asarray(sorted(unmatched_detections))
                predicted=slot_position[slots]+slot_velocity[slots]/args.fps
                distances=np.linalg.norm(predicted[:,None,:2]-detections[detected][None,:,:2],axis=2)
                row,column=np.unravel_index(np.argmin(distances),distances.shape);slot=int(slots[row]);detection=int(detected[column])
                threshold=min(6.0,1.5+.5*int(slot_misses[slot]))*1000
                if distances[row,column]>threshold: break
                delta=detections[detection]-slot_position[slot];candidate_velocity=.6*slot_velocity[slot]+.4*delta*args.fps
                velocity_norm=np.linalg.norm(candidate_velocity[:2]);slot_velocity[slot]=candidate_velocity*min(1,12000/max(velocity_norm,1e-6))
                blend=.35 if slot_misses[slot]>0 else 1.0;desired=(1-blend)*predicted[row]+blend*detections[detection];move=desired-slot_position[slot];move_norm=np.linalg.norm(move[:2]);slot_position[slot]+=move*min(1,400/max(move_norm,1e-6));slot_misses[slot]=0;unmatched_slots.remove(slot);unmatched_detections.remove(detection)
            missed_slots=np.asarray(sorted(unmatched_slots),dtype=np.int64)
            if len(missed_slots):
                slot_position[missed_slots]+=slot_velocity[missed_slots]/args.fps;slot_velocity[missed_slots]*=.85;slot_misses[missed_slots]+=1
            for detection in list(unmatched_detections):
                if not available_slots: break
                slot=int(available_slots.pop(0));slot_position[slot]=detections[detection];slot_velocity[slot]=0;slot_misses[slot]=0
            visible=slot_misses<=hold_frames;person_root[frame,visible]=slot_position[visible];person_mask[frame,visible]=1
            person_age[frame]=(timeline[frame]-timestamp)*1000
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,fps=np.float32(args.fps),first_t=np.float64(first),ball_root=ball_root,
                        ball_age=ball_age,ball_confidence=ball_confidence,ball_valid=ball_valid,
                        person_root=person_root,person_mask=person_mask,person_age=person_age)
    print(f"saved {count} frames, {len(ball_events)} ball and {len(person_events)} person events to {args.output}")
    return 0


if __name__=="__main__": raise SystemExit(main())
