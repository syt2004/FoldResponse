"""Unpinned plastic paper with a paper-only support for the selected IPC backend."""

import numpy as np
from uipc import view
from uipc.constitution import (
    ElasticModuli2D,
    NeoHookeanShell,
    StressPlasticDiscreteShellBending,
)
from uipc.geometry import ground, label_surface, trimesh


def add_supported_paper(scene, hand_contacts, contact_distance=0.00002, mesh_path=None, grasp_assist=False,
                        virtual_thumb_contacts=(), assist_stiffness=None, dt=.005, score_pattern=None,
                        hand_paper_friction=None, hand_floor=False, hand_floor_audit=None,
                        hand_paper_resistance=1e8):
    if hand_paper_friction is not None and (
            not np.isfinite(hand_paper_friction) or hand_paper_friction < 0):
        raise ValueError('Hand-paper friction must be finite and nonnegative')
    if not np.isfinite(hand_paper_resistance) or hand_paper_resistance<=0:
        raise ValueError('Hand-paper normal resistance must be positive and finite')
    # Match the validated 40 cm fixture mesh, without any fixture constraints.
    width = np.pi * 0.0004
    fine = width / 8
    collar = width / 2 + fine * np.arange(1, 5)
    xs = np.unique(
        np.r_[
            np.linspace(-0.2, -collar[-1], 17),
            -collar,
            np.linspace(-width / 2, width / 2, 9),
            collar,
            np.linspace(collar[-1], 0.2, 17),
        ]
    )
    zs = np.linspace(-0.2, 0.2, 17)
    q = np.array([[x, 0.0, z] for z in zs for x in xs])
    nx = len(xs)
    faces = []
    for j in range(len(zs) - 1):
        for i in range(nx - 1):
            k = j * nx + i
            faces.extend([[k, k + 1, k + nx], [k + 1, k + nx + 1, k + nx]])
    faces = np.array(faces, np.int32)
    if mesh_path is not None:
        with np.load(mesh_path, allow_pickle=False) as archive:
            q, faces = archive['positions'].copy(), archive['triangles'].astype(np.int32)
        if (q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all()
            or not np.allclose(q[:, 1], 0., atol=1e-12)
            or faces.ndim != 2 or faces.shape[1] != 3
            or faces.min() < 0 or faces.max() >= len(q)):
            raise ValueError('Custom paper mesh must be finite, flat, and triangular')
        tri = q[faces][:, :, [0, 2]]
        area2 = np.linalg.det(np.stack((tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=-1))
        if (area2 <= 1e-14).any():
            raise ValueError('Degenerate or inconsistently oriented paper triangle')
    mesh = trimesh(q, faces)
    label_surface(mesh)
    profile = None
    if score_pattern is not None:
        from fold_env.scored_paper import score_profile, edge_parameters
        profile = score_profile(score_pattern)
    youngs = 1e10 if profile is None else profile.get('membrane_youngs_modulus_pa', 1e10)
    NeoHookeanShell().apply_to(
        mesh, ElasticModuli2D.youngs_poisson(youngs, 0.0), 1000.0, 5e-5
    )
    StressPlasticDiscreteShellBending().apply_to(mesh, 0.4e-3 / 24, 0.0, 0.0)
    edges = np.asarray(view(mesh.edges().topo())).reshape(-1, 2)
    lengths = np.linalg.norm(q[edges[:, 1]] - q[edges[:, 0]], axis=1)
    view(mesh.edges().find("bending_yield_stress")).reshape(-1)[:] = (
        (0.4e-3 / 12) * 200 * lengths
    )
    if profile is not None:
        stiffness, yield_stress, _ = edge_parameters(q, edges, profile)
        view(mesh.edges().find('bending_stiffness')).reshape(-1)[:] = stiffness
        view(mesh.edges().find('bending_yield_stress')).reshape(-1)[:] = yield_stress
    table = scene.contact_tabular()
    paper_contact = table.create("paper")
    support_contact = table.create("paper_only_support")
    paper_contact.apply_to(mesh)
    if hand_paper_friction is not None or hand_paper_resistance!=1e8:
        # Tangential friction is independent of the normal collision barrier.
        # Explicit overrides retain every hand/paper collision pair.
        for contact in hand_contacts:
            table.insert(paper_contact, contact,
                         .6 if hand_paper_friction is None else hand_paper_friction,
                         hand_paper_resistance, True)
    if profile is not None and ('self_friction' in profile or 'self_contact' in profile):
        # Explicit optional zero-thickness approximation for paper layers.
        # Support contact and material forces remain active in either mode.
        table.insert(paper_contact, paper_contact, profile.get('self_friction', .6),
                     1e8, profile.get('self_contact', True))
    for contact in virtual_thumb_contacts:
        # The local soft attachment replaces selected grasp-pad contacts.
        # virtual_thumb excludes the thumb; virtual_pinch also excludes the
        # index distal body. Other bodies retain contact for pressing.
        table.insert(paper_contact, contact, 0.6, 1e8, False)
    if grasp_assist:
        from uipc.constitution import SoftPositionConstraint
        from fold_env.grasp_assist import ASSIST_CONFIG
        SoftPositionConstraint().apply_to(mesh, ASSIST_CONFIG['strength_ratio'])
        if assist_stiffness is not None:
            # Native soft-constraint energy is .5*s*m*|x-aim|^2, whereas
            # physical potential energy is multiplied by dt^2. Normalize
            # s=k*dt^2/m so fine crease vertices are not weakly attached.
            mass = 1000.*np.asarray(view(mesh.vertices().find('volume'))).reshape(-1)
            if not np.isfinite(mass).all() or (mass <= 0).any():
                raise ValueError('Assisted paper requires positive native vertex masses')
            view(mesh.vertices().find('strength_ratio')).reshape(-1)[:] = assist_stiffness*dt**2/mass
    paper_object = scene.objects().create("free_plastic_paper")
    slot, _ = paper_object.geometries().create(mesh)
    if grasp_assist:
        # Register this geometry with the native animation/constraint update.
        # The common action environment fills targets before world.advance().
        scene.animator().insert(paper_object, lambda info: None)
    height = -(contact_distance + 5e-5)
    support = ground(height)
    support_contact.apply_to(support)
    for hand_contact in hand_contacts:
        table.insert(support_contact, hand_contact, 0.3, 1e8, False)
    table.insert(support_contact, paper_contact, 0.3, 1e8, True)
    scene.objects().create("paper_only_support").geometries().create(support)
    if hand_floor:
        from fold_env.scene_layout import HAND_FLOOR
        floor_contact=table.create('physical_hand_floor')
        floor=ground(HAND_FLOOR['height_m'])
        floor_contact.apply_to(floor)
        for contact in [*hand_contacts,paper_contact]:
            table.insert(floor_contact,contact,HAND_FLOOR['friction'],
                         HAND_FLOOR['normal_resistance'],True)
        pairs=[]
        for contact in hand_contacts:
            model=table.at(floor_contact.id(),contact.id())
            pair=dict(hand_body=contact.name(),enabled=model.is_enabled(),
                      friction=model.friction_rate(),normal_resistance=model.resistance())
            if not pair['enabled'] or pair['normal_resistance']!=HAND_FLOOR['normal_resistance']:
                raise RuntimeError('Physical hand-floor collision pair is missing')
            pairs.append(pair)
        if hand_floor_audit is not None:
            hand_floor_audit.update(contract=dict(HAND_FLOOR),native_pairs=pairs)
        scene.objects().create('physical_hand_floor').geometries().create(floor)
    return slot, q, faces, height
