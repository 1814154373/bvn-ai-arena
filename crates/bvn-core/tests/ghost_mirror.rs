// Seat-symmetry regression for two *simultaneous* directions. The natural
// setup builds real tournament meter: no starting resources or state edits.
use _bvn_core::{config::GameDataBundle, engine::MatchEngine, state::{Action,FighterStateKind}};
use std::path::Path;

fn game() -> MatchEngine {
    let data=GameDataBundle::load_from_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")).unwrap();
    MatchEngine::new_with_map(&data,"ichigo","ichigo",0,Some(15),true,true,Some("standard_arena")).unwrap()
}
fn natural() -> MatchEngine {
    let mut e=game();
    for tick in 1..450 {
        let a=if tick<=25 {Action::MoveRight} else {Action::Attack} as u8;
        e.step(a,a);
        if (0..2).all(|i| e.fighters[i].qi>=60. && e.action_mask_for(i)[Action::GhostRise as usize]) {break;}
    }
    for _ in 0..80 {
        if e.fighters.iter().all(|f| f.state==FighterStateKind::Idle) {break;}
        e.step(0,0);
    }
    for _ in 0..20 {
        if e.fighters[1].x-e.fighters[0].x < e.rules.ghost_step_distance {break;}
        e.step(2,2);
    }
    let gap=e.fighters[1].x-e.fighters[0].x;
    assert!(gap>0. && gap<e.rules.ghost_step_distance); // the lunge will cross the rise
    assert!(e.fighters.iter().all(|f| f.qi>=60. && !f.stamina_overload));
    e
}
fn mirror(first:&MatchEngine, swapped:&MatchEngine) {
    for i in 0..2 {
        let a=&first.fighters[i]; let b=&swapped.fighters[1-i];
        assert!((a.x+b.x - first.map.width).abs()<0.01, "{}, {}",a.x,b.x);
        assert!((a.y-b.y).abs()<0.01);
        assert_eq!(a.facing,-b.facing,"seat dependence: {} / {}",a.facing,b.facing);
        assert_eq!(a.state,b.state);assert_eq!(a.qi,b.qi);assert_eq!(a.hp,b.hp);assert_eq!(a.stamina,b.stamina);
        let dx=first.fighters[1-i].x-a.x;
        if a.ghost_lunge_dir != 0. && dx.abs()>0.01 { assert_eq!(a.facing,dx.signum()); }
        assert_eq!(a.ghost_steps_used,1);assert_eq!(b.ghost_steps_used,1);
    }
}
#[test]
fn simultaneous_lunge_rise_and_double_movement_have_no_seat_advantage() {
    let e=natural();
    for (a,b) in [(19,17),(17,19),(19,19),(17,17)] {
        let mut left=e.clone();let mut right=e.clone();
        left.step(a,b);right.step(b,a);mirror(&left,&right);
        for _ in 0..22 {left.step(0,0);right.step(0,0);mirror(&left,&right);}
    }
}
#[test]
fn corner_snapshot_and_tie_fallback_are_mirrored() {
    for (ax,bx) in [(55.,100.), (1015.,1095.), (500.,640.)] {
        for (a,b) in [(19,17),(17,19),(19,19)] {
            let mut left=game();let mut right=game();let width=left.map.width;
            for (i,x) in [ax,bx].into_iter().enumerate() {
                left.fighters[i].x=x;right.fighters[1-i].x=width-x;
                left.fighters[i].qi=100.;right.fighters[1-i].qi=100.;
            }
            left.step(a,b);right.step(b,a);mirror(&left,&right);
        for _ in 0..22 {left.step(0,0);right.step(0,0);mirror(&left,&right);}
        }
    }
}
