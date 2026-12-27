use _bvn_core::{config::GameDataBundle, engine::MatchEngine, state::{Action as A,FighterStateKind as S,NUM_ACTIONS}};
use std::path::Path;

fn engine(p:&str, q:&str)->MatchEngine {
    let bundle=GameDataBundle::load_from_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")).unwrap();
    MatchEngine::new(&bundle,p,q,0,Some(15),true,true).unwrap()
}
fn act(g:&mut MatchEngine, i:usize, a:A) {
    let mut cmd=[0,0]; cmd[i]=a as u8;
    g.step(cmd[0],cmd[1]);
}
fn frame_event(g:&MatchEngine, i:usize, s:&str)->bool {
    g.replay_frames.last().unwrap().events.contains(&format!("p{}_{}",i+1,s))
}
#[test]
fn new_atomic_directions_from_spawn_on_both_seats_all_roster() {
    assert_eq!(NUM_ACTIONS,21);
    for id in ["ichigo","naruto","sasuke","uryuu"] {
        for i in 0..2 { for a in [A::GhostRise,A::GhostDown] {
            let mut g=engine(id,id);
            assert_eq!(g.rules.ruleset_id,"sports_v5"); assert_eq!(g.fighters[i].qi,0.);
            g.fighters[i].qi=60.;
            let (x,j)=(g.fighters[i].x,g.fighters[i].jumps_left);
            assert!(g.action_mask_for(i)[a as usize]);
            act(&mut g,i,a);
            assert!(frame_event(&g,i,if a==A::GhostRise {"ghost_rise"} else {"ghost_ground_lunge"}));
            let f=&g.fighters[i];
            assert_eq!(f.ghost_steps_used,1); assert_eq!(f.qi,0.); assert_eq!(f.stamina,20.);
            assert_eq!(f.jumps_left,j);
            if a==A::GhostRise {
                assert_eq!(f.x,x);
                if id=="ichigo" {
                    assert_eq!(f.y,0.);
                    assert_eq!(f.vy,6.);
                    g.step(0,0);
                    assert_eq!(g.fighters[i].y,6.);
                } else {assert!(f.y>0.);}
            }
            else {assert_eq!(f.x,x);assert_eq!(f.y,0.);
                for _ in 0..22 {g.step(0,0);}
                assert_eq!((g.fighters[i].x-x).abs(),88.);
                assert_eq!(g.fighters[i].invuln_frames,1);}
            assert_eq!(g.stats().p1_hits_landed+g.stats().p2_hits_landed,0);
        }}
    }
}
#[test]
fn inputs_are_atomic_on_platform_or_while_falling_with_no_jumps() {
    let mut g=engine("ichigo","naruto");g.fighters[0].qi=100.;g.fighters[0].x=250.;g.fighters[0].y=145.;
    act(&mut g,0,A::GhostDown);assert!(frame_event(&g,0,"ghost_ground_lunge"));
    assert_eq!(g.fighters[0].y,145.); assert!(g.fighters[0].on_ground);assert_eq!(g.fighters[0].drop_through_timer,0);
    for a in [A::GhostRise,A::GhostDown] {
        let mut e=engine("naruto","ichigo");let f=&mut e.fighters[0];
        f.state=S::Jump;f.qi=100.;f.on_ground=false;f.y=90.;f.vy=-2.;f.jumps_left=0;
        act(&mut e,0,a);assert_eq!(e.fighters[0].jumps_left,0);
        assert!(frame_event(&e,0,if a==A::GhostRise {"ghost_rise"} else {"ghost_dive"}));
        assert_eq!(e.fighters[0].y>90.,a==A::GhostRise);
    }
}
#[test]
fn own_state_resource_and_contact_boundaries_are_independent() {
    for a in [A::GhostRise,A::GhostDown] {
        for state in [S::Hitstun,S::Blockstun,S::GuardBreak,S::Knockdown,S::Wakeup,S::GhostStep,S::Substitution,S::ReiatsuBurst,S::Dash] {
            let mut g=engine("ichigo","naruto");let f=&mut g.fighters[0];
            f.qi=100.;f.state=state;f.stun_remaining=8;f.invuln_frames=0;
            assert!(!g.action_mask_for(0)[a as usize],"{state:?}");
            act(&mut g,0,a);assert_eq!(g.fighters[0].ghost_steps_used,0);
        }
        for m in ["attack_1","ranged","bisha","air_bisha","bisha_up","bisha_super"] {
            let mut g=engine("sasuke","naruto");let idx=g.fighter_cfgs[0].move_idx(m).unwrap();
            let f=&mut g.fighters[0];f.state=S::Attack;f.current_move_idx=Some(idx);f.qi=100.;
            assert!(!f.move_has_hit && !f.move_was_blocked);
            let may=m=="attack_1" || m=="ranged";
            assert_eq!(g.action_mask_for(0)[a as usize],may);
            act(&mut g,0,a);assert_eq!(g.fighters[0].ghost_steps_used,may as u32);
        }
        for (q,sp,expected) in [(59.,25.,false),(60.,24.,true),(60.,25.,true)] {
            let mut g=engine("ichigo","naruto");g.fighters[0].qi=q;g.fighters[0].stamina=sp;
            assert_eq!(g.action_mask_for(0)[a as usize],expected);
            act(&mut g,0,a); assert_eq!(g.fighters[0].ghost_steps_used,expected as u32);
        }
    }
}
