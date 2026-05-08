import React, { useMemo } from 'react';
import { Sphere, Cylinder } from '@react-three/drei';
import * as THREE from 'three';

// Sadece İSG için anlamlı olan temel eklemleri kullanıyoruz (Gereksiz yüz ve parmak noktalarını eledik)
const OHS_CONNECTIONS = [
  // Gövde (Spine / Torso)
  ["LEFT_SHOULDER", "RIGHT_SHOULDER"],
  ["LEFT_SHOULDER", "LEFT_HIP"],
  ["RIGHT_SHOULDER", "RIGHT_HIP"],
  ["LEFT_HIP", "RIGHT_HIP"],
  
  // Boyun ve Kafa bağlantısı
  ["LEFT_SHOULDER", "NOSE"],
  ["RIGHT_SHOULDER", "NOSE"],

  // Kollar
  ["LEFT_SHOULDER", "LEFT_ELBOW"],
  ["LEFT_ELBOW", "LEFT_WRIST"],
  ["RIGHT_SHOULDER", "RIGHT_ELBOW"],
  ["RIGHT_ELBOW", "RIGHT_WRIST"],

  // Bacaklar
  ["LEFT_HIP", "LEFT_KNEE"],
  ["LEFT_KNEE", "LEFT_ANKLE"],
  ["RIGHT_HIP", "RIGHT_KNEE"],
  ["RIGHT_KNEE", "RIGHT_ANKLE"]
];

const REQUIRED_POINTS = [
  "NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
  "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", 
  "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE"
];

// Kalın ve hacimli kemik çizen alt bileşen
function Bone({ start, end, color }) {
  const { position, rotation, length } = useMemo(() => {
    const s = new THREE.Vector3(start.x, start.y, start.z);
    const e = new THREE.Vector3(end.x, end.y, end.z);
    
    const length = s.distanceTo(e);
    const position = s.clone().lerp(e, 0.5); // İki noktanın ortası
    
    const axis = new THREE.Vector3(0, 1, 0); // Silindirin varsayılan yönü (Y ekseni)
    const direction = e.clone().sub(s).normalize();
    const quaternion = new THREE.Quaternion().setFromUnitVectors(axis, direction);
    const euler = new THREE.Euler().setFromQuaternion(quaternion);
    
    return { position, rotation: euler, length };
  }, [start, end]);

  return (
    <Cylinder args={[0.025, 0.025, length, 12]} position={position} rotation={rotation}>
      <meshStandardMaterial 
        color={color} 
        emissive={color} 
        emissiveIntensity={0.4}
        transparent 
        opacity={0.85}
        roughness={0.2}
        metalness={0.8}
      />
    </Cylinder>
  );
}

export default function Avatar({ person }) {
  if (!person || !person.world_landmarks) return null;

  const scale = 1.6;
  const points = {};
  
  // Sadece ihtiyacımız olan noktaları çıkarıyoruz
  REQUIRED_POINTS.forEach(name => {
    const lm = person.world_landmarks[name];
    if (lm) {
      points[name] = new THREE.Vector3(
        lm.x * scale, 
        -lm.y * scale, 
        -lm.z * scale
      );
    }
  });

  // Risk Rengi
  let riskColor = "#00ff44";
  if (person.risk && person.risk.includes("Tehlikeli")) riskColor = "#ff0044";
  else if (person.risk && person.risk.includes("Dikkat")) riskColor = "#ffaa00";

  return (
    <group position={[0, 1.2, 0]}>
      {/* Ana Eklemler (Küreler) */}
      {Object.entries(points).map(([name, pos]) => {
        // Kafayı (NOSE) biraz daha büyük yapalım ki belirgin olsun
        const size = name === "NOSE" ? 0.08 : 0.04;
        return (
          <Sphere key={name} args={[size, 16, 16]} position={pos}>
            <meshStandardMaterial 
              color={riskColor} 
              emissive={riskColor} 
              emissiveIntensity={0.6} 
              roughness={0.1} 
              metalness={0.9} 
            />
          </Sphere>
        );
      })}

      {/* İskelet Kemikleri (Hacimli Silindirler) */}
      {OHS_CONNECTIONS.map(([startName, endName], i) => {
        const start = points[startName];
        const end = points[endName];
        if (!start || !end) return null;
        return (
          <Bone key={i} start={start} end={end} color={riskColor} />
        );
      })}
    </group>
  );
}
